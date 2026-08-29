"""Encode an end-to-end trained Gaussian scene into a CRGS1 bitstream."""

import argparse
import json
import os

from compression.scene_codec import SceneCodecConfig, encode_scene


def resolve_ply(path, iteration=None):
    if os.path.isfile(path):
        return path
    candidates = []
    if iteration is not None:
        candidates.append(
            os.path.join(
                path, "point_cloud", "iteration_{}".format(iteration), "point_cloud.ply"
            )
        )
    candidates.extend([
        os.path.join(path, "point_cloud", "iteration_30000", "point_cloud.ply"),
        os.path.join(path, "point_cloud.ply"),
    ])
    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate
    pc_root = os.path.join(path, "point_cloud")
    if os.path.isdir(pc_root):
        found = []
        for name in os.listdir(pc_root):
            ply = os.path.join(pc_root, name, "point_cloud.ply")
            if not name.startswith("iteration_") or not os.path.isfile(ply):
                continue
            try:
                found.append((int(name.split("_", 1)[1]), ply))
            except ValueError:
                continue
        if found:
            found.sort()
            return found[-1][1]
    raise FileNotFoundError("no point_cloud.ply found under {}".format(path))


def load_quantization_manifest(path):
    if not os.path.isdir(path):
        return {}
    manifest_path = os.path.join(path, "compression_config.json")
    if not os.path.isfile(manifest_path):
        return {}
    with open(manifest_path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def load_side_information(path):
    if not os.path.isdir(path):
        return {}
    result = {}
    cfg_path = os.path.join(path, "cfg_args")
    if os.path.isfile(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as handle:
            result["cfg_args"] = handle.read()
    exposure_path = os.path.join(path, "exposure.json")
    if os.path.isfile(exposure_path):
        with open(exposure_path, "r", encoding="utf-8") as handle:
            result["exposure"] = json.load(handle)
    return result


def load_compression_state(path):
    if not os.path.isdir(path):
        return None
    state_path = os.path.join(path, "compression_state.pt")
    if not os.path.isfile(state_path):
        return None
    import torch
    state = torch.load(state_path, map_location="cpu")

    def to_numpy(value):
        if torch.is_tensor(value):
            return value.detach().cpu().numpy()
        if isinstance(value, dict):
            return {key: to_numpy(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return type(value)(to_numpy(item) for item in value)
        return value

    state = to_numpy(state)
    if state.get("format") != "causal_sh_residuals" or state.get("version") != 1:
        raise ValueError("unsupported compression_state.pt schema")
    return state


def encode_model(model_path, bitstream_path, iteration=None):
    """Encode a trained model directory using its learned compression state."""
    ply_path = resolve_ply(model_path, iteration=iteration)
    side_information = load_side_information(model_path)
    compression_state = load_compression_state(model_path)
    if compression_state is None:
        raise FileNotFoundError(
            "CRGS1 encoding requires {}/compression_state.pt".format(model_path)
        )
    return encode_scene(
        ply_path, bitstream_path, SceneCodecConfig(),
        side_information=side_information,
        compression_state=compression_state,
    )


def write_compression_eval(model_path, encode_result, bitstream_path, metrics=None):
    """Write the official codec summary next to the training run."""
    bitstream_bytes = os.path.getsize(bitstream_path)
    n_gaussians = int(encode_result["n_gaussians"])
    summary = {
        "bitstream_path": bitstream_path,
        "bitstream_bytes": bitstream_bytes,
        "bitstream_mb": bitstream_bytes / (1024.0 * 1024.0),
        "bits_per_gaussian": 8.0 * bitstream_bytes / max(n_gaussians, 1),
        "n_gaussians": n_gaussians,
        "n_pruned": int(encode_result.get("n_pruned", 0)),
        "training_state_used": bool(encode_result.get("training_state_used", False)),
        "format": encode_result.get("format"),
        "version": encode_result.get("version"),
        "geometry_model": encode_result.get("geometry_model"),
        "appearance_model": encode_result.get("appearance_model"),
    }
    if "component_bytes" in encode_result:
        components = {
            name: int(value)
            for name, value in encode_result["component_bytes"].items()
        }
        if sum(components.values()) != bitstream_bytes:
            raise ValueError("codec component byte audit does not match file size")
        summary["component_bytes"] = components
        grouped = {
            "hierarchy": 0, "geometry": 0, "dc_opacity": 0,
            "sh_base": 0, "sh_enhancement": 0, "side_information": 0,
        }
        for name, value in components.items():
            if name in ("leaf_lengths", "super_lengths"):
                key = "hierarchy"
            elif name.startswith(("root_", "child_", "geometry_")):
                key = "geometry"
            elif name in ("dc", "opacity"):
                key = "dc_opacity"
            elif name.startswith("sh_refine"):
                key = "sh_enhancement"
            elif name.startswith("sh_"):
                key = "sh_base"
            else:
                key = "side_information"
            grouped[key] += value
        summary["component_groups"] = grouped
    if metrics:
        for key in ("PSNR", "SSIM", "LPIPS", "FPS", "test_views"):
            if key in metrics:
                summary[key] = metrics[key]
    output = os.path.join(model_path, "compression_eval.json")
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Representative--Residual 3DGS encoder")
    parser.add_argument("--model_path", "-m", required=True)
    parser.add_argument("--output", "-o", required=True)
    args = parser.parse_args()
    result = encode_model(
        args.model_path, args.output,
    )
    print(json.dumps(result, indent=2))

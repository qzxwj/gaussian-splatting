"""Encode a trained explicit 3DGS PLY into an RRGS bitstream."""

import argparse
import json
import os

from utils.rr_codec import QuantizationConfig, compress_ply
from utils.rr_paper_codec import PaperCodecConfig, compress_ply_v2
from utils.rr_v3_codec import compress_ply_v3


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
    manifest_path = os.path.join(path, "rr_quantization.json")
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


def load_paper_state(path):
    if not os.path.isdir(path):
        return None
    state_path = os.path.join(path, "rr_paper_state.pt")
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

    return to_numpy(state)


def load_v3_state(path):
    if not os.path.isdir(path):
        return None
    state_path = os.path.join(path, "rr_v3_state.pt")
    if not os.path.isfile(state_path):
        return None
    import torch
    return torch.load(state_path, map_location="cpu")


def encode_model(
    model_path,
    bitstream_path,
    codec_format="rrgs2",
    preset=None,
    no_qat_state=False,
    iteration=None,
    grouping_mode="representative_residual",
    xyz_absolute_bits=None,
    xyz_residual_step=None,
    scale_step=None,
    rotation_step=None,
    opacity_step=None,
    feature_step=None,
    codec_group_min_size=None,
    codec_group_max_size=None,
):
    """Encode a trained model directory or PLY into an RRGS bitstream."""
    if codec_format not in ("rrgs3", "rrgs2", "rrgs1"):
        raise ValueError("codec_format must be rrgs3, rrgs2, or rrgs1")
    ply_path = resolve_ply(model_path, iteration=iteration)
    side_information = load_side_information(model_path)
    if codec_format == "rrgs3":
        v3_state = None if no_qat_state else load_v3_state(model_path)
        if v3_state is None:
            raise FileNotFoundError(
                "RRGS3 requires {}/rr_v3_state.pt".format(model_path)
            )
        return compress_ply_v3(
            ply_path, bitstream_path, v3_state,
            side_information=side_information,
        )
    if codec_format == "rrgs2":
        manifest = load_quantization_manifest(model_path)
        paper_state = None if no_qat_state else load_paper_state(model_path)
        resolved_preset = preset or (
            paper_state.get("preset") if paper_state is not None
            else manifest.get("preset", "quality")
        )
        return compress_ply_v2(
            ply_path, bitstream_path,
            PaperCodecConfig.for_preset(resolved_preset),
            side_information=side_information,
            paper_state=paper_state,
        )
    manifest = load_quantization_manifest(model_path)
    defaults = QuantizationConfig()
    overrides = {
        "xyz_absolute_bits": xyz_absolute_bits,
        "xyz_residual_step": xyz_residual_step,
        "scale_step": scale_step,
        "rotation_step": rotation_step,
        "opacity_step": opacity_step,
        "feature_step": feature_step,
        "codec_group_min_size": codec_group_min_size,
        "codec_group_max_size": codec_group_max_size,
    }

    def setting(name):
        command_line = overrides[name]
        if command_line is not None:
            return command_line
        return manifest.get(name, getattr(defaults, name))

    config = QuantizationConfig(
        xyz_absolute_bits=setting("xyz_absolute_bits"),
        xyz_residual_step=setting("xyz_residual_step"),
        scale_step=setting("scale_step"),
        rotation_step=setting("rotation_step"),
        opacity_step=setting("opacity_step"),
        feature_step=setting("feature_step"),
        codec_group_min_size=setting("codec_group_min_size"),
        codec_group_max_size=setting("codec_group_max_size"),
        grouping_mode=grouping_mode,
    )
    return compress_ply(
        ply_path, bitstream_path, config,
        side_information=side_information,
    )


def write_codec_eval(model_path, encode_result, bitstream_path, metrics=None):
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
        "preset": encode_result.get("preset"),
        "qat_state_used": bool(encode_result.get("qat_state_used", False)),
        "format": encode_result.get("format"),
        "version": encode_result.get("version"),
    }
    if metrics:
        for key in ("PSNR", "SSIM", "LPIPS", "FPS"):
            if key in metrics:
                summary[key] = metrics[key]
    output = os.path.join(model_path, "codec_eval.json")
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Representative--Residual 3DGS encoder")
    parser.add_argument("--model_path", "-m", required=True)
    parser.add_argument("--output", "-o", required=True)
    parser.add_argument("--format", choices=("rrgs3", "rrgs2", "rrgs1"), default="rrgs3")
    parser.add_argument(
        "--preset", choices=("quality", "balanced", "aggressive")
    )
    parser.add_argument(
        "--no_qat_state", action="store_true",
        help="fit RRGS2 offline instead of using rr_paper_state.pt",
    )
    parser.add_argument("--xyz_absolute_bits", type=int)
    parser.add_argument("--xyz_residual_step", type=float)
    parser.add_argument("--scale_step", type=float)
    parser.add_argument("--rotation_step", type=float)
    parser.add_argument("--opacity_step", type=float)
    parser.add_argument("--feature_step", type=float)
    parser.add_argument("--codec_group_min_size", type=int)
    parser.add_argument("--codec_group_max_size", type=int)
    parser.add_argument(
        "--grouping_mode",
        choices=("representative_residual", "morton", "singleton"),
        default="representative_residual",
        help="RR codec, Morton-only context ablation, or independent absolute coding",
    )
    args = parser.parse_args()
    result = encode_model(
        args.model_path, args.output,
        codec_format=args.format,
        preset=args.preset,
        no_qat_state=args.no_qat_state,
        grouping_mode=args.grouping_mode,
        xyz_absolute_bits=args.xyz_absolute_bits,
        xyz_residual_step=args.xyz_residual_step,
        scale_step=args.scale_step,
        rotation_step=args.rotation_step,
        opacity_step=args.opacity_step,
        feature_step=args.feature_step,
        codec_group_min_size=args.codec_group_min_size,
        codec_group_max_size=args.codec_group_max_size,
    )
    print(json.dumps(result, indent=2))

"""HAC-style encode → decode → codec_eval.json summary."""

from __future__ import annotations

import json
import os
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
TESTS = os.path.dirname(__file__)
if TESTS not in sys.path:
    sys.path.insert(0, TESTS)

from compress import encode_model, write_codec_eval
from test_rr_codec import _make_ply
from utils.rr_codec import decompress_to_ply, restore_side_information
from utils.rr_paper_codec import MAGIC_V2, decompress_to_ply_v2


def test_skip_codec_defaults_off():
    from argparse import ArgumentParser
    from arguments import OptimizationParams
    parser = ArgumentParser()
    OptimizationParams(parser)
    defaults = parser.parse_args([])
    assert defaults.skip_codec is False
    assert defaults.rr_qat is False
    enabled = parser.parse_args(["--skip_codec", "--rr_qat"])
    assert enabled.skip_codec is True
    assert enabled.rr_qat is True


def test_encode_decode_writes_codec_eval():
    with tempfile.TemporaryDirectory() as directory:
        ply_dir = os.path.join(directory, "point_cloud", "iteration_30000")
        os.makedirs(ply_dir)
        source = os.path.join(ply_dir, "point_cloud.ply")
        n_gaussians = 19
        _make_ply(source, n=n_gaussians)
        with open(os.path.join(directory, "cfg_args"), "w", encoding="utf-8") as handle:
            handle.write("Namespace(eval=True)")
        bitstream_path = os.path.join(directory, "bitstreams", "model.rrgs")
        encode_result = encode_model(directory, bitstream_path)
        assert os.path.isfile(bitstream_path)
        assert encode_result["bitstream_bytes"] == os.path.getsize(bitstream_path)
        assert encode_result["n_gaussians"] == n_gaussians

        decoded_ply = os.path.join(
            directory, "decoded", "point_cloud", "iteration_30000", "point_cloud.ply"
        )
        with open(bitstream_path, "rb") as handle:
            magic = handle.read(len(MAGIC_V2))
        if magic == MAGIC_V2:
            header = decompress_to_ply_v2(bitstream_path, decoded_ply)
        else:
            header = decompress_to_ply(bitstream_path, decoded_ply)
        restore_side_information(header, os.path.join(directory, "decoded"))
        assert os.path.isfile(decoded_ply)

        summary = write_codec_eval(directory, encode_result, bitstream_path)
        assert summary["bitstream_bytes"] == os.path.getsize(bitstream_path)
        assert summary["n_gaussians"] == n_gaussians
        eval_path = os.path.join(directory, "codec_eval.json")
        with open(eval_path, "r", encoding="utf-8") as handle:
            saved = json.load(handle)
        assert saved["bitstream_bytes"] == os.path.getsize(bitstream_path)
        assert "n_gaussians" in saved
        assert saved["n_gaussians"] == n_gaussians
        assert "FPS" not in saved

        fps_summary = write_codec_eval(
            directory, encode_result, bitstream_path,
            metrics={"PSNR": 23.5, "SSIM": 0.85, "LPIPS": 0.18, "FPS": 142.6},
        )
        assert fps_summary["FPS"] == 142.6
        with open(eval_path, "r", encoding="utf-8") as handle:
            saved = json.load(handle)
        assert saved["FPS"] == 142.6
        assert saved["PSNR"] == 23.5


if __name__ == "__main__":
    test_skip_codec_defaults_off()
    test_encode_decode_writes_codec_eval()
    print("all codec eval tests passed")

"""Decode a CRGS1 bitstream into a standard renderable 3DGS PLY."""

import argparse
import json
import os

from compression.scene_io import restore_side_information
from compression.scene_codec import MAGIC, decode_scene


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CRGS1 scene decoder")
    parser.add_argument("--bitstream", "-i", required=True)
    parser.add_argument("--model_path", "-m", required=True)
    args = parser.parse_args()
    output = args.model_path
    if not output.endswith(".ply"):
        output = os.path.join(output, "point_cloud", "iteration_30000", "point_cloud.ply")
    with open(args.bitstream, "rb") as handle:
        magic = handle.read(len(MAGIC))
    if magic != MAGIC:
        raise ValueError("input is not a CRGS1 bitstream")
    result = decode_scene(args.bitstream, output)
    model_root = args.model_path if not args.model_path.endswith(".ply") else os.path.dirname(args.model_path)
    restore_side_information(result, model_root)
    print(json.dumps({"output": output, "header": result}, indent=2))

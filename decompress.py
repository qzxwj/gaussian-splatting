"""Decode an RRGS bitstream into a standard renderable 3DGS PLY."""

import argparse
import json
import os

from utils.rr_codec import decompress_to_ply, restore_side_information
from utils.rr_paper_codec import MAGIC_V2, decompress_to_ply_v2
from utils.rr_v3_codec import MAGIC_V3, decompress_to_ply_v3


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Representative--Residual 3DGS decoder")
    parser.add_argument("--bitstream", "-i", required=True)
    parser.add_argument("--model_path", "-m", required=True)
    args = parser.parse_args()
    output = args.model_path
    if not output.endswith(".ply"):
        output = os.path.join(output, "point_cloud", "iteration_30000", "point_cloud.ply")
    with open(args.bitstream, "rb") as handle:
        magic = handle.read(len(MAGIC_V2))
    if magic == MAGIC_V3:
        result = decompress_to_ply_v3(args.bitstream, output)
    elif magic == MAGIC_V2:
        result = decompress_to_ply_v2(args.bitstream, output)
    else:
        result = decompress_to_ply(args.bitstream, output)
    model_root = args.model_path if not args.model_path.endswith(".ply") else os.path.dirname(args.model_path)
    restore_side_information(result, model_root)
    print(json.dumps({"output": output, "header": result}, indent=2))

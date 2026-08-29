"""Inspect actual bytes of the final CRGS1 bitstream without decoding it."""

import argparse
import json
from compression.scene_codec import MAGIC, inspect_scene


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect CRGS1 component bit allocation")
    parser.add_argument("--bitstream", "-i", required=True)
    args = parser.parse_args()
    with open(args.bitstream, "rb") as handle:
        magic = handle.read(len(MAGIC))
    if magic != MAGIC:
        raise ValueError("input is not a CRGS1 bitstream")
    report = inspect_scene(args.bitstream)
    print(json.dumps(report, indent=2))

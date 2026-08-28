"""Inspect actual bytes of an RRGS1 or RRGS2 bitstream without decoding it."""

import argparse
import json
import os
import struct

from utils.rr_paper_codec import MAGIC_V2, inspect_v2
from utils.rr_v3_codec import MAGIC_V3, inspect_v3


def inspect_v1(path):
    with open(path, "rb") as handle:
        magic = handle.read(6)
        if magic != b"RRGS1\x00":
            raise ValueError("unknown RRGS bitstream")
        length_raw = handle.read(4)
        if len(length_raw) != 4:
            raise ValueError("truncated RRGS1 header")
        header = json.loads(handle.read(struct.unpack("<I", length_raw)[0]).decode("utf-8"))
    components = {
        name: int(info["length"]) for name, info in header["streams"].items()
    }
    return {
        "version": 1,
        "n_gaussians": header["n_gaussians"],
        "bitstream_bytes": os.path.getsize(path),
        "bits_per_gaussian": 8.0 * os.path.getsize(path) / max(int(header["n_gaussians"]), 1),
        "component_bytes": dict(sorted(components.items(), key=lambda item: -item[1])),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect RRGS component bit allocation")
    parser.add_argument("--bitstream", "-i", required=True)
    args = parser.parse_args()
    with open(args.bitstream, "rb") as handle:
        magic = handle.read(len(MAGIC_V2))
    if magic == MAGIC_V3:
        report = inspect_v3(args.bitstream)
    elif magic == MAGIC_V2:
        report = inspect_v2(args.bitstream)
    else:
        report = inspect_v1(args.bitstream)
    print(json.dumps(report, indent=2))

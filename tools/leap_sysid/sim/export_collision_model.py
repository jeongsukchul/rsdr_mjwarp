"""Export the source hand to a version- and hash-verified compiled model."""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco as mj

from collision_model import load_hand_model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    metadata = args.out.with_suffix(args.out.suffix + ".json")
    if args.out.exists() or metadata.exists():
        raise FileExistsError("refusing to replace existing model or metadata")
    model, source_hash = load_hand_model()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    mj.mj_saveModel(model, str(args.out))
    metadata.write_text(json.dumps({"source_sha256": source_hash,
                                    "binary_sha256": hashlib.sha256(args.out.read_bytes()).hexdigest(),
                                    "mujoco_version": mj.__version__}, indent=2) + "\n")
    print(args.out, metadata)


if __name__ == "__main__":
    main()

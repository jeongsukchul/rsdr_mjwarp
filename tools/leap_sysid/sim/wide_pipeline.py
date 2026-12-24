"""Process a LEAP capture, or acquire one supervised trial. No automatic rearming."""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "previous", "policy", "out", "weights"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--policy-train", type=Path)
    parser.add_argument("--extra", type=Path, action="append", default=[])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--log", type=Path)
    source.add_argument("--port")
    parser.add_argument("--arm-once", action="store_true")
    parser.add_argument("--amplitude", type=int, choices=(100, 150), default=150)
    args = parser.parse_args()
    for p in (
        args.model,
        args.previous,
        args.policy,
        args.weights,
        args.policy_train,
        args.log,
        *args.extra,
    ):
        if p and not p.is_file():
            parser.error(f"missing input {p}")
    if bool(args.port) != args.arm_once:
        parser.error("use --log offline or --port with --arm-once for one supervised trial")
    if args.extra and not args.policy_train:
        parser.error("--extra requires --policy-train")
    out = args.out
    out.mkdir(parents=True, exist_ok=False)

    def run(name, *flags):
        subprocess.run([sys.executable, Path(__file__).with_name(name), *flags], check=True)

    log = args.log
    if args.port:
        log = out / "capture.jsonl"
        run(
            "wide_pose_sysid.py",
            "--model",
            args.model,
            "--port",
            args.port,
            "--out",
            log,
            "--amplitude",
            str(args.amplitude),
            "--rr-loop",
            "--arm-once",
        )
    common = ["--log", log, "--model", args.model, "--policy", args.policy, "--previous", args.previous]
    variants = {"wide": []}
    if args.policy_train:
        variants["mixed"] = ["--policy-train", args.policy_train]
        for path in args.extra:
            variants["mixed"].extend(["--extra", path])
    report = {}
    for name, options in variants.items():
        d = out / name
        run("fit_wide_pose.py", *common, *options, "--out", d)
        row = json.loads((d / "comparison.json").read_text())
        run(
            "preview_wide_s14.py",
            "--model",
            d / "refit.mjb",
            "--weights",
            args.weights,
            "--out",
            d / "preview.json",
        )
        preview = json.loads((d / "preview.json").read_text())
        report[name] = dict(
            termination=json.loads((d / "termination.json").read_text())["event"],
            rmse={
                key: {k: r["rmse"] for k, r in row[key]["calculated_profile"].items()}
                for key in ("pose3", "H2")
            },
            s14_preview_minimum_mm=preview["minimum_mm"],
        )
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print("Analysis and offline S14 preview only. No deployment or policy commands.")


if __name__ == "__main__":
    main()

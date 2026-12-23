"""Summarize completed and aborted ID 3 excitation logs without changing them."""

import argparse
import json
import math
from pathlib import Path


def summarize(path):
    events = [json.loads(line) for line in path.read_text().splitlines()]
    pre = events[0]
    samples = [event for event in events if event["event"] == "sample"]
    post = next((event for event in events if event["event"] == "post"), {})
    off = next((event for event in events if event["event"] == "off"), {})
    result = {"log": str(path), "axis": pre["axis"], "amplitude_ticks": pre["amp"],
              "frequency_hz": pre["freq"], "samples": len(samples),
              "reason": post.get("reason", off.get("reason")),
              "off_verified": off.get("verified"),
              "post_torque_off": all(not r["torque"] and not r["hw"]
                                     for r in post.get("rows", [])) if post else None}
    if samples:
        result["ranges"] = {key: [min(row[key] for row in samples),
                                  max(row[key] for row in samples)]
                            for key in ("cmd", "traj", "q", "cur", "v", "temp")}
        result["peak_abs_current_raw"] = max(abs(row["cur"]) for row in samples)
        for name, first, second in (("cmd_q", "cmd", "q"),
                                    ("cmd_traj", "cmd", "traj"),
                                    ("traj_q", "traj", "q")):
            result[name + "_rmse_ticks"] = math.sqrt(sum(
                (row[first]-row[second])**2 for row in samples) / len(samples))
        worst = max(samples, key=lambda row: abs(row["cmd"]-row["q"]))
        result["worst_sample"] = {key: worst[key]
                                  for key in ("sec", "cmd", "traj", "q", "cur", "v")}
        lo, hi = result["ranges"]["cmd"]
        outside = next((row for row in samples if not lo <= row["traj"] <= hi), None)
        result["first_trajectory_outside_command_range"] = (
            {key: outside[key] for key in ("sec", "cmd", "traj", "q", "gv", "cur", "v")}
            if outside else None
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    output = json.dumps([summarize(p) for p in args.logs], ensure_ascii=False,
                        indent=2, allow_nan=False)
    if args.out:
        args.out.write_text(output + "\n")
    print(output)

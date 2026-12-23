"""Summarize model-guarded zero recovery and a separate torque-off readback."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "hardware"))
from model_limits import limits_for


def analyze(log, readback):
    events = [json.loads(line) for line in log.read_text().splitlines()]
    pre = next(e for e in events if e["event"] == "pre")
    hold = [e for e in events if e["event"] == "hold"]
    post = next(e for e in events if e["event"] == "post")
    off = next(e for e in events if e["event"] == "off")
    if events[-1]["event"] != "complete" or not post.get("restored") or not off.get("verified") or not hold:
        raise ValueError("Recovery incomplete or OFF/settings unverified")
    data = [json.loads(line) for line in readback.read_text().splitlines()]
    if data[-1]["event"] != "end":
        raise ValueError("Readback incomplete")
    rows = next(e["rows"] for e in reversed(data) if e["event"] == "sample")
    if len(rows) != 16 or any(r["torque"] or r["hw"] for r in rows):
        raise ValueError("Readback has active torque or hardware error")
    cfg, bounds = limits_for(rows)
    target = pre["target"]
    return {"recovery_log": str(log), "readback_log": str(readback),
            "initial_outside": pre["model_recovery"]["outside"],
            "duration_seconds": hold[-1]["t"]-hold[0]["t"], "frames": len(hold),
            "targets": target,
            "last_hold_error_ticks": [r["q"]-t for r, t in zip(hold[-1]["rows"], target)],
            "post_error_ticks": [r["q"]-t for r, t in zip(post["rows"], target)],
            "peak_abs_current_raw": [max(abs(e["rows"][i]["cur"]) for e in hold) for i in range(16)],
            "peak_temp_c": max(r["temp"] for e in hold for r in e["rows"]),
            "live_q": [r["q"] for r in rows],
            "live_outside": [{"id": i, "name": cfg["names"][i], "q": row["q"],
                              "bounds": bounds[i]} for i, row in enumerate(rows)
                             if not bounds[i][0] <= row["q"] <= bounds[i][1]],
            "off_verified": True, "settings_restored": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("readback", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    text = json.dumps(analyze(args.log, args.readback), ensure_ascii=False, indent=2)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)

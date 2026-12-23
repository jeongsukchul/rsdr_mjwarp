"""Plan nominal MuJoCo middle-50% joint excursions; no hardware writes."""

import json
import math
import random
from pathlib import Path

import model_limits

HZ = 80
STEP_INTERVAL = 8  # one motor tick per 0.1 seconds
EPOCH_SECONDS = 120
EPOCHS = 24
SEED = 17


def plan(rows):
    cfg, bounds = model_limits.limits_for(rows)
    turn = cfg["ticks_per_turn"]
    radians_per_tick = math.tau / turn
    endpoints = []
    reference = []
    for i, row in enumerate(rows):
        origin = ((row["q"] + turn // 2) // turn) * turn if i == 13 else cfg["zero_ticks"][i]
        low, high = cfg["limits_rad"][i]
        width = high-low
        lower = origin + math.ceil((low + 0.25*width) / radians_per_tick)
        upper = origin + math.floor((low + 0.75*width) / radians_per_tick)
        if not bounds[i][0] <= lower < upper <= bounds[i][1]:
            raise RuntimeError(f"ID {i} invalid coverage interval")
        if not bounds[i][0] <= origin <= bounds[i][1]:
            raise RuntimeError(f"ID {i} zero outside model limits")
        endpoints.append((lower, upper))
        reference.append(origin)

    rng = random.Random(SEED)
    targets = [[endpoints[i][rng.randrange(2)] for i in range(16)] for _ in range(EPOCHS)]
    for i, (lower, upper) in enumerate(endpoints):
        if {row[i] for row in targets} != {lower, upper}:
            raise RuntimeError(f"ID {i} lacks both endpoints")
    max_delta = max(
        max(abs(endpoint-reference[i]) for endpoint in endpoints[i])
        if j == 0 else abs(targets[j][i] - targets[j-1][i])
        for j in range(EPOCHS) for i in range(16)
    )
    move_seconds = max_delta * STEP_INTERVAL / HZ
    if move_seconds + 2 > EPOCH_SECONDS:
        raise RuntimeError("epoch cannot reach and hold all targets")
    return {"source_sha256": cfg["source_sha256"], "names": cfg["names"],
            "bounds_ticks": bounds, "reference_ticks": reference,
            "central_50_ticks": endpoints, "initial_outside": [
                i for i, row in enumerate(rows) if not bounds[i][0] <= row["q"] <= bounds[i][1]
            ], "hz": HZ, "step_interval": STEP_INTERVAL, "epoch_seconds": EPOCH_SECONDS,
            "epochs": EPOCHS, "duration_seconds": EPOCHS*EPOCH_SECONDS,
            "minimum_planned_dwell_seconds": EPOCH_SECONDS-move_seconds,
            "seed": SEED, "epoch_targets": targets}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("positions", type=Path, help="JSON list of 16 absolute motor ticks")
    args = parser.parse_args()
    positions = json.loads(args.positions.read_text())
    if len(positions) != 16 or any(type(x) is not int for x in positions):
        parser.error("expected a JSON list of 16 integer positions")
    print(json.dumps(plan([{"q": q} for q in positions]), indent=2))

"""Nominal motor-to-MuJoCo bounds and guarded recovery from an outside start."""

import json
import math
from pathlib import Path

CONTRACT = Path(__file__).resolve().parents[1] / "model_joint_limits.json"


def limits_for(rows):
    cfg = json.loads(CONTRACT.read_text())
    if len(rows) != 16 or len(cfg["limits_rad"]) != 16 or len(cfg["names"]) != 16:
        raise RuntimeError("invalid model joint contract")
    turn = cfg["ticks_per_turn"]
    scale = math.tau / turn
    bounds = []
    for i, row in enumerate(rows):
        origin = ((row["q"] + turn//2) // turn)*turn if i == 13 else cfg["zero_ticks"][i]
        low, high = cfg["limits_rad"][i]
        bounds.append((origin + math.ceil(low / scale), origin + math.floor(high / scale)))
    return cfg, bounds


class RecoveryGuard:
    """Allow an outside start only to approach an in-range target, never worsen it."""

    def __init__(self, rows, targets):
        self.cfg, self.bounds = limits_for(rows)
        if len(targets) != 16:
            raise RuntimeError("invalid target frame")
        self.entered = {"q": [], "traj": []}
        self.envelopes = []
        self.outside = []
        for i, (row, target, (low, high)) in enumerate(zip(rows, targets, self.bounds, strict=True)):
            if not low <= target <= high:
                raise RuntimeError(f"ID {i} target outside model range")
            q = row["q"]
            if q < low or q > high:
                self.outside.append(i)
            # Two encoder ticks cover the previously approved startup tolerance.
            self.envelopes.append((min(q-2, low), max(q+2, high)))
            for key in self.entered:
                self.entered[key].append(low <= row[key] <= high)
        self.observe(rows, "initial")

    def observe(self, rows, stage):
        if len(rows) != 16:
            raise RuntimeError("incomplete model-limit frame")
        for i, row in enumerate(rows):
            low, high = self.bounds[i]
            for key, states in self.entered.items():
                value = row[key]
                if low <= value <= high:
                    states[i] = True
                else:
                    allowed_low, allowed_high = self.envelopes[i]
                    if states[i] or not allowed_low <= value <= allowed_high:
                        raise RuntimeError(f"ID {i} {stage} {key} outside model recovery envelope: {value}")
            if stage == "hold" and not low <= row["goal"] <= high:
                raise RuntimeError(f"ID {i} {stage} goal outside model range")


class StrictGuard:
    """Stop when a sampled commanded, measured, or trajectory tick leaves the model."""

    def __init__(self, bounds):
        self.bounds = bounds

    def observe(self, rows, targets):
        if len(rows) != 16 or len(targets) != 16:
            raise RuntimeError("incomplete model-limit frame")
        for i, (row, target, (low, high)) in enumerate(zip(rows, targets, self.bounds, strict=True)):
            for key, value in (("target", target), ("q", row["q"]), ("traj", row["traj"])):
                if not low <= value <= high:
                    raise RuntimeError(f"ID {i} {key} outside nominal model range: {value}")

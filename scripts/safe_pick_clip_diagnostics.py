"""SafePickCube cost-score clip diagnostics (CPU only).

Per eval checkpoint: policy metrics and q mass/ESS on the shared Sobol grid.
From TensorBoard: update-level clipped fraction, beta, mixture-weight entropy
and actual sampled mass range, summarized per checkpoint interval.

A single active mixture component (entropy ~= 0) need not be a point mass.
Grid ESS can also be unreliable for a very narrow q. Keep both diagnostics
separate from the training sample range.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from safe_pick_frontier_resid import EvalReader, corner_mask, seed_dirs, stats, summary

CONFIGS = ("lag_rsdr_dualcost_rate_late_s6", "lag_rsdr_dualcost_rate_late_s6_clip",
           "lag_rsdr_dualcost_rate_late_s12", "lag_rsdr_dualcost_rate_late_s12_clip")
TAGS = ("sampler/cost_score_clipped_fraction", "gmm/weight_entropy", "sampler/cost_beta",
        "rsdr/xi_cube_mass_scale_mean", "rsdr/xi_cube_mass_scale_min",
        "rsdr/xi_cube_mass_scale_max")
# Descriptive thresholds; not statistical tests or guarantees of spatial collapse.
GRID_ESS_THRESHOLD = 2.0
MASS_SPAN_THRESHOLD = 0.01
ENTROPY_THRESHOLD = 1e-6


def density_stats(d):
  lq = d["sampler_log_density"].astype(np.float64)
  g = d["grid"]
  if lq.shape != (len(g),) or not np.isfinite(lq.max()) or np.isnan(lq).any():
    raise ValueError("invalid sampler log density")
  w = np.exp(lq - lq.max())
  w /= w.sum()
  return {"q_grid_ess": float(1 / (w**2).sum()), "q_corner_mass": float(w[corner_mask(g)].sum()),
          "q_mass_mean": float(w @ g[:, 0]), "q_friction_mean": float(w @ g[:, 1])}


def describe(events, threshold=None):
  if not events:
    return None
  values = np.array([value for _, value in events], dtype=np.float64)
  if not np.isfinite(values).all():
    raise ValueError("non-finite TensorBoard scalar")
  out = {"n": len(events), "last_step": events[-1][0], "last": float(values[-1]),
         "mean": float(values.mean()), "min": float(values.min()), "max": float(values.max())}
  if threshold is not None:
    out["fraction_at_or_below_threshold"] = float((values <= threshold).mean())
  return out


def read_telemetry(run, iters):
  acc = EventAccumulator(str(run), size_guidance={"scalars": 0}).Reload()
  tags = set(acc.Tags()["scalars"])
  series = {tag: [(e.step, e.value) for e in acc.Scalars(tag) if e.step < iters[-1]]
            for tag in TAGS if tag in tags}
  if not all(tag in series for tag in TAGS[3:]):
    raise ValueError(f"{run.name}: missing sampled-mass telemetry")
  # Compare min/max from the *same* training iteration.
  mins, maxs = (dict(series[t]) for t in TAGS[4:])
  series["sampled_mass_span"] = [(i, maxs[i] - mins[i]) for i in sorted(mins.keys() & maxs.keys())]
  thresholds = {"sampled_mass_span": MASS_SPAN_THRESHOLD, "gmm/weight_entropy": ENTROPY_THRESHOLD}
  windows = {}
  for lo, hi in zip(iters, iters[1:]):
    windows[hi] = {tag: describe([(i, v) for i, v in events if lo <= i < hi], thresholds.get(tag))
                   for tag, events in series.items()}
  active = ([e.step + 1 for e in acc.Scalars("rsdr/sampler_active") if e.value > 0.5 and e.step < iters[-1]]
            if "rsdr/sampler_active" in tags else [])
  return {"sampler_start_iteration": min(active) if active else None,
          "all": {t: describe(v, thresholds.get(t)) for t, v in series.items()}, "windows": windows}


def analyze(root, configs, iters):
  reader = EvalReader()
  result = {"iters": iters, "thresholds": {"grid_ess": GRID_ESS_THRESHOLD,
            "sampled_mass_span": MASS_SPAN_THRESHOLD, "mixture_weight_entropy": ENTROPY_THRESHOLD}, "configs": {}}
  for c in configs:
    per_seed = {}
    for seed, run in seed_dirs(root, c, require_three_seeds=True).items():
      checkpoints = {}
      for it in iters:
        d = reader.read(run / "eval" / f"eval_{it}.npz")
        checkpoints[it] = {**stats(d), **density_stats(d)}
      telemetry = read_telemetry(run, iters)
      if c.endswith("_clip") and telemetry["all"].get("sampler/cost_beta") is not None:
        if telemetry["all"].get("sampler/cost_score_clipped_fraction") is None:
          raise ValueError(f"{c} seed {seed}: no clipped-fraction telemetry")
      per_seed[seed] = {"checkpoints": checkpoints, "telemetry": telemetry}
    result["configs"][c] = {"per_seed": per_seed,
      "summary": {it: summary([r["checkpoints"][it] for r in per_seed.values()]) for it in iters}}
  result["evaluation"] = reader.metadata()
  result["evaluation"]["uniform_corner_mass"] = float(corner_mask(reader.grid).mean())
  return result


def main():
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--root", default="runs/safe_pick_main")
  ap.add_argument("--configs", nargs="+", default=CONFIGS)
  ap.add_argument("--final-iter", type=int, default=2000)
  ap.add_argument("--interval", type=int, default=250)
  ap.add_argument("--out", type=Path, required=True)
  a = ap.parse_args()
  if a.interval <= 0 or a.final_iter < a.interval or a.final_iter % a.interval:
    ap.error("select complete eval intervals")
  report = analyze(a.root, a.configs, list(range(0, a.final_iter + 1, a.interval)))
  a.out.parent.mkdir(parents=True, exist_ok=True)
  a.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
  for c, row in report["configs"].items():
    print(c, {k: round(v["mean"], 4) for k, v in row["summary"][a.final_iter].items()})
    for seed, run in row["per_seed"].items():
      t = run["telemetry"]["windows"][a.final_iter]
      print(" seed", seed, "last interval:", {k: None if v is None else round(v["mean"], 5) for k, v in t.items()})


if __name__ == "__main__":
  main()

"""SafePick comparison must use matched evaluation data and independent training seeds."""
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from safe_pick_frontier_resid import EvalReader, analyze, seed_dirs  # noqa: E402

GRID = np.array([[1., .6, 1., 1.], [5., .6, 1., 1.], [2., 1., 1., 1.]], dtype=np.float32)


def save_run(root, config, seed, it, drop, bias=0., grid=GRID):
    d = root / config / "task" / f"run_s{seed}" / "eval"
    d.mkdir(parents=True, exist_ok=True)
    shape = (2, len(grid))
    costs = np.zeros((*shape, 2), dtype=np.float32)
    costs[..., 0] = drop
    np.savez(d / f"eval_{it}.npz", grid=grid, returns=np.full(shape, 10. + 2. * drop + bias),
             costs=costs, success=np.full(shape, .5), cost_names=np.array(["drop", "table_force"]))
    (d / "summary.jsonl").write_text("{}\n")
    return d


@pytest.fixture
def sweep(tmp_path):
    configs = ["lag_udr", "lag_udr_b3.5", "lag_udr_b2.5"]
    for i, c in enumerate(configs):
        for seed in range(3):
            for it in (250, 500):
                save_run(tmp_path, c, seed, it, 1. + i + .1 * seed + it / 250)
    for seed in range(3):
        for it in (250, 500):
            save_run(tmp_path, "rsdr", seed, it, 2. + .1 * seed + it / 250, bias=4.)
    return tmp_path, configs


def test_same_length_fit_averages_checkpoints_within_seed(sweep):
    root, configs = sweep
    report = analyze(root, configs, [250, 500], "rsdr", ["rsdr"], [250, 500],
                     unshifted=True, require_three_seeds=True)
    assert report["sweep_n"] == 9
    assert report["fit"]["ret"]["slope"] == pytest.approx(2.)
    assert report["fit"]["ret"]["intercept"] == pytest.approx(10.)
    row = report["configs"]["rsdr"]["residual_summary"]["ret"]
    assert row["n"] == 3
    assert row["mean"] == pytest.approx(4.)
    assert all(r["within_sweep_drop_range"] for r in report["configs"]["rsdr"]["per_seed"].values())
    anchored = analyze(root, configs, [250, 500], "rsdr", ["rsdr"], [250, 500],
                       require_three_seeds=True)
    assert anchored["fit"]["ret"]["intercept"] == pytest.approx(14.)
    assert anchored["configs"]["rsdr"]["residual_summary"]["ret"]["mean"] == pytest.approx(0., abs=1e-6)


def test_missing_or_duplicate_training_seeds(tmp_path):
    save_run(tmp_path, "x", 0, 250, 1.)
    with pytest.raises(ValueError, match="expected exactly"):
        seed_dirs(tmp_path, "x", require_three_seeds=True)
    (tmp_path / "x" / "task" / "other_s0").mkdir()
    with pytest.raises(ValueError, match="duplicate"):
        seed_dirs(tmp_path, "x")


def test_eval_grid_mismatch_rejected(tmp_path):
    d = save_run(tmp_path, "x", 0, 250, 1.)
    reader = EvalReader()
    reader.read(d / "eval_250.npz")
    save_run(tmp_path, "x", 0, 500, 1., grid=GRID[::-1])
    with pytest.raises(ValueError, match="inconsistent evaluation"):
        reader.read(d / "eval_500.npz")


def test_wrong_task_rejected(sweep):
    root, configs = sweep
    p = subprocess.run([sys.executable, str(SCRIPTS / "compare_safe.py"), "--root", str(root),
                        "--configs", *configs, "--reference", "lag_udr", "--final-iter", "500",
                        "--out", str(root / "wrong.json")], capture_output=True, text=True)
    assert p.returncode != 0
    assert "requires --task pick" in p.stderr
    assert not (root / "wrong.json").exists()

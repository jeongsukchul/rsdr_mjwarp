"""No hardware. Cross-check memory, coordinates and held-out data."""

import sys
from audit import ROOT, OUT, A, json, np, csv

sys.path.insert(0, str(ROOT / "sim"))
sys.path.insert(0, str(ROOT / "calibration"))
from leap_id13 import decode as original
from shadow import Policy, decode, cfg, home
from fit import read
import torch


def tests():
    torch.set_num_threads(1)
    for n in (-12, 0, 3, 2048, 4089, 4097):
        rows = [dict(hw=0, q=n, v=0) for _ in range(16)]
        np.testing.assert_allclose(decode(rows)[0], [original(i, n) for i in range(16)])
    for file in sorted((ROOT / "weights").glob("s*.pt")):
        p = Policy(file)
        for step in range(6):
            a, u = p.step(home, np.zeros(16), np.zeros(16), True)
            np.testing.assert_allclose(u, home + 0.6 * a)
            assert int(p.hist.episode) == step % p.net.episodes
    held = json.loads((OUT / "comparison.json").read_text())
    train = json.loads((OUT / "model.json").read_text())["train"]
    assert len(held) == 2 and all(r["file"] not in train for r in held)
    assert read(next((A / "current/id3_sweep").glob("*_06.jsonl"))) is None
    for path in (OUT / "shadow_s14_s0.jsonl", OUT / "cube_s14_s0.jsonl"):
        rows = list(map(json.loads, path.open()))
        gaps = np.array([np.array(r["target_rad"]) - r["q"] for r in rows])
        with path.with_suffix(".csv").open("w", newline="") as fp:
            w = csv.writer(fp)
            w.writerow(
                [
                    "id",
                    "name",
                    "first_gap_deg",
                    "peak_abs_gap_deg",
                    "peak_frame",
                    "outside_frames",
                ]
            )
            for i, name in enumerate(cfg["names"]):
                col = np.rad2deg(gaps[:, i])
                w.writerow(
                    [
                        i,
                        name,
                        col[0],
                        max(abs(col)),
                        abs(col).argmax(),
                        sum(i in r["out_of_range"] for r in rows),
                    ]
                )
        if "cube" in path.name:
            assert sorted(set(r["episode"] for r in rows)) == [0, 1, 2, 3]
    print(
        "PASS coordinates, 6 checkpoints, episode rollover, split, interrupted block and output audit"
    )


if __name__ == "__main__":
    tests()

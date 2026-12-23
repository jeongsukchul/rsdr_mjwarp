"""Read-only inventory checks. All generated files go to results/."""

import csv, json, hashlib
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
A = ROOT / "archive"
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify():
    manifest = ROOT / "sha256.json"
    if not manifest.is_file():
        raise SystemExit("Missing local data. See tools/leap_sysid/README.md")
    # Verify the original inputs only. Repository code can evolve independently.
    inputs = {
        name: digest for name, digest in json.loads(manifest.read_text()).items()
        if name.startswith(("archive/", "weights/", "reference/"))
        or name in ("results/contract.json", "results/hand.mjb")
    }
    original = json.loads((A / "initial/source_sha256.json").read_text())
    for base, table in [
        (A / "initial", original),
        (ROOT, inputs),
    ]:
        for f, h in table.items():
            if sha(base / f) != h:
                raise ValueError(f"changed: {f}")
    print("Verified", len(original), "initial files and", len(table), "local inputs")


def passive():
    with (OUT / "passive.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(
            [
                "file",
                "rows",
                "bad",
                "events",
                "read_p95_ms",
                "largest_range_id",
                "range_ticks",
            ]
        )
        for p in sorted((A / "initial/sysid").glob("*.csv")):
            rows = list(csv.DictReader(p.open(encoding="utf-8-sig")))
            good = [
                r
                for r in rows
                if r.get("rc") == "0" and all(r.get("q" + str(i)) for i in range(16))
            ]
            e = p.with_suffix(".events.json")
            events = len(json.loads(e.read_text())) if e.exists() else "unknown"
            fields = []
            if good:
                q = np.array([[int(r["q" + str(i)]) for i in range(16)] for r in good])
                span = np.ptp(np.unwrap(q, period=4096, axis=0), axis=0)
                dt = [float(r["end_s"]) - float(r["start_s"]) for r in good]
                fields = [
                    round(np.percentile(dt, 95) * 1000, 3),
                    span.argmax(),
                    int(span.max()),
                ]
            writer.writerow([p.name, len(rows), len(rows) - len(good), events, *fields])
    with (OUT / "history.json").open("w") as out:
        json.dump(
            {
                p.name: json.loads(p.read_text())
                for p in (A / "current").glob("*summary.json")
            },
            out,
            indent=2,
        )


if __name__ == "__main__":
    verify()
    passive()

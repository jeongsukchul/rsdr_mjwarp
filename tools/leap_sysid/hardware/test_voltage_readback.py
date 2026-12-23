"""Voltage and nominal-bound report tests without hardware access."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analyze_voltage_readback import analyze


class VoltageReadbackTest(unittest.TestCase):
    def test_voltage_and_invalid_records(self):
        rows = [{"torque": 0, "hw": 0, "voltage": 51, "q": 2048} for _ in range(16)]
        rows[0]["q"] = 1838
        rows[13]["q"] = 4096
        frames = [{"event": "sample", "t": 0.0, "rows": rows},
                  {"event": "sample", "t": 1.0, "rows": rows},
                  {"event": "end", "frames": 2}]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "readback.jsonl"
            path.write_text("".join(json.dumps(x)+"\n" for x in frames))
            report = analyze(path)
            self.assertEqual(report["min_voltage_dV"], [51] * 16)
            self.assertEqual([x["id"] for x in report["last_outside_model"]], [0])
            frames[-1]["frames"] = 3
            path.write_text("".join(json.dumps(x)+"\n" for x in frames))
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                analyze(path)


if __name__ == "__main__":
    unittest.main()

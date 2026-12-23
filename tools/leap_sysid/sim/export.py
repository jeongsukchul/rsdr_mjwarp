"""Export the repository hand MJCF into a local compiled model for CPU checks."""

import runpy, json
from pathlib import Path
import mujoco as mj
import numpy as np

root = Path(__file__).resolve().parents[1]
asset = runpy.run_path(str(root.parents[1] / "src/rsdr_mjwarp/assets/leap.py"))
spec = asset["hand_spec"]()
cube = spec.worldbody.add_body(name="cube")
cube.add_freejoint(name="cube_freejoint")
cube.add_geom(
    name="cube",
    type=mj.mjtGeom.mjGEOM_BOX,
    size=[0.035] * 3,
    mass=0.108,
    friction=(0.3, 0.05, 0.0001),
    conaffinity=2,
    condim=3,
)
model = spec.compile()
names = [model.joint(i).name for i in range(16)]
if tuple(names) != asset["JOINTS"] or not np.array_equal(
    model.actuator_trnid[:, 0], np.arange(16)
):
    raise ValueError("joint or actuator order mismatch")
cfg = dict(
    names=names,
    home=asset["HOME"],
    ctrlrange=model.actuator_ctrlrange.tolist(),
    limits=model.jnt_range.tolist(),
    zero=[0 if i == 13 else 2048 for i in range(16)],
    dt=0.05,
    scale=0.6,
    version=mj.__version__,
)
out = root / "results" / "export"
out.mkdir(parents=True, exist_ok=True)
(out / "contract.json").write_text(json.dumps(cfg, indent=2))
mj.mj_saveModel(model, str(out / "hand.mjb"))
print("exported", mj.__version__, names)

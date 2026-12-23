"""Load a verified compiled hand or the repository's source hand model."""

import hashlib
import json
import os
import runpy
from pathlib import Path

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
ASSET = ROOT / "src/rsdr_mjwarp/assets/leap.py"
JOINTS = tuple(f"{s}_{j}" for s in ("if", "mf", "rf") for j in ("mcp", "rot", "pip", "dip")) + (
    "th_cmc", "th_axl", "th_mcp", "th_ipl")


def load_hand_model(binary=None):
    binary = binary or os.environ.get("LEAP_SYSID_COLLISION_MJB")
    if binary:
        path = Path(binary)
        meta = json.loads(path.with_suffix(path.suffix + ".json").read_text())
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if meta.get("binary_sha256") != digest or meta.get("mujoco_version") != mj.__version__:
            raise ValueError("compiled model hash or MuJoCo version mismatch")
        model = mj.MjModel.from_binary_path(str(path))
        model_hash = meta["source_sha256"]
    else:
        ref = Path(os.getenv("RSDR_LEAP_REF", ROOT.parent / "rsdr_mujoco"))
        xml = ref / "custom_envs/manipulation/leap_hand/xmls/leap_rh_mjx.xml"
        model_hash = hashlib.sha256(xml.read_bytes()).hexdigest()
        model = runpy.run_path(str(ASSET))["hand_spec"]().compile()
    names = tuple(mj.mj_id2name(model, mj.mjtObj.mjOBJ_JOINT, i) for i in range(model.njnt))
    if (names != JOINTS or model.nq != 16 or model.nu != 16
            or not np.array_equal(model.jnt_qposadr, np.arange(16))
            or not np.array_equal(model.actuator_trnid[:, 0], np.arange(16))):
        raise ValueError("model joint, qpos, or actuator order mismatch")
    return model, model_hash

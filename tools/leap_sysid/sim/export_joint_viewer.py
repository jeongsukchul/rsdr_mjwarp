"""Export a self-contained browser viewer for the LEAP Hand and a recorded pose."""

import argparse
import base64
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np

from collision_model import JOINTS, load_hand_model
from staged_sysid import Clearance, z


TEMPLATE = Path(__file__).with_name("joint_viewer.html")
SCALE = math.tau / 4096
PD_ID = 14
THUMB_PAIR = ("th_px_collision_1", "palm_collision_10")


def pack_array(values, dtype):
    return base64.b64encode(np.asarray(values, dtype=dtype).tobytes()).decode("ascii")


def mesh_data(model, index):
    vert = int(model.mesh_vertadr[index])
    face = int(model.mesh_faceadr[index])
    vertices = model.mesh_vert[vert:vert + model.mesh_vertnum[index]]
    triangles = model.mesh_face[face:face + model.mesh_facenum[index]]

    # Cluster the display mesh at 0.55 mm. The collision sweep uses the full model.
    cells = np.rint(vertices / .00055).astype(int)
    _, inverse, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    reduced = np.stack([np.bincount(inverse, weights=vertices[:, col]) / counts
                        for col in range(3)], axis=1)
    faces = inverse[triangles]
    faces = faces[np.all(faces != np.roll(faces, 1, axis=1), axis=1)]
    _, first = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
    faces = faces[np.sort(first)]
    if len(reduced) >= 65536 or np.max(np.abs(reduced)) >= .32767:
        raise ValueError(f"mesh {index} exceeds viewer encoding range")
    return {
        "vertices": pack_array(np.rint(reduced * 100000), "<i2"),
        "triangles": pack_array(faces, "<u2"),
    }


def geometry(model, name):
    geom = model.geom(name)
    index = geom.id
    if model.geom_type[index] != mj.mjtGeom.mjGEOM_BOX:
        raise ValueError(f"expected a box for {name}")
    return {
        "body": int(model.geom_bodyid[index]),
        "position": geom.pos.tolist(),
        "rotation": geom.quat.tolist(),
        "halfSize": geom.size.tolist(),
    }


def build_data(model, model_hash, current, pd_lower):
    zero = np.array([z.zero(i, int(tick)) for i, tick in enumerate(current)])
    lower = zero + np.ceil(model.jnt_range[:, 0] / SCALE).astype(int)
    upper = zero + np.floor(model.jnt_range[:, 1] / SCALE).astype(int)
    clearance = Clearance(model, zero, SCALE)
    if not 0 <= pd_lower <= lower[PD_ID]:
        raise ValueError("ID 14 PD floor must be between 0 and its model floor")
    ranges = np.stack((np.minimum(lower, current), np.maximum(upper, current)), axis=1)
    ranges[PD_ID, 0] = min(ranges[PD_ID, 0], max(0, pd_lower - 150))
    bodies = []
    for index in range(model.nbody):
        body = model.body(index)
        joint = int(model.body_jntadr[index])
        if model.body_jntnum[index] > 1 or (joint >= 0 and model.jnt_type[joint] != mj.mjtJoint.mjJNT_HINGE):
            raise ValueError(f"unsupported articulation at {body.name}")
        bodies.append({
            "parent": int(model.body_parentid[index]),
            "position": body.pos.tolist(),
            "rotation": body.quat.tolist(),
            "joint": joint,
            "axis": model.jnt_axis[joint].tolist() if joint >= 0 else None,
            "pivot": model.jnt_pos[joint].tolist() if joint >= 0 else None,
        })
    visuals = []
    for index in range(model.ngeom):
        if model.geom_group[index] != 2 or model.geom_type[index] != mj.mjtGeom.mjGEOM_MESH:
            continue
        geom = model.geom(index)
        material = int(model.geom_matid[index])
        color = (model.mat_rgba[material] if material >= 0 else geom.rgba).tolist()[:3]
        visuals.append({
            "body": int(model.geom_bodyid[index]),
            "mesh": int(model.geom_dataid[index]),
            "position": geom.pos.tolist(),
            "rotation": geom.quat.tolist(),
            "color": color,
        })
    pair_ids = [model.geom(name).id for name in THUMB_PAIR]

    def distances(ticks):
        total, _ = clearance.measure(ticks)
        pair = mj.mj_geomDistance(model, clearance.data, *pair_ids, .2, None)
        return round(total * 1000, 4), round(pair * 1000, 4)

    sweeps = []
    for index, (lo, hi) in enumerate(ranges):
        ticks = set(range(lo, hi + 1, 8)) | {hi, current[index], zero[index], lower[index]}
        if index == PD_ID:
            ticks.add(pd_lower)
        pose = current.copy()
        samples = []
        for tick in sorted(ticks):
            pose[index] = tick
            samples.append([int(tick), *distances(pose)])
        sweeps.append(samples)
    reference_poses = [
        current.tolist(),
        zero.tolist(),
        [int(a) for a in np.clip(current, lower, upper)],
    ]
    checks = []
    for ticks in reference_poses:
        all_mm, pair_mm = distances(ticks)
        checks.append({
            "ticks": ticks,
            "all_mm": all_mm,
            "pair_mm": pair_mm,
            "bodyPositions": clearance.data.xpos.tolist(),
        })
    return {
        "modelHash": model_hash,
        "ticks": current.tolist(),
        "zero": zero.tolist(),
        "lower": lower.tolist(),
        "upper": upper.tolist(),
        "pdLower": pd_lower,
        "ranges": ranges.tolist(),
        "names": JOINTS,
        "bodies": bodies,
        "visuals": visuals,
        "meshes": [mesh_data(model, idx) for idx in range(model.nmesh)],
        "boxes": [geometry(model, name) for name in THUMB_PAIR],
        "sweeps": sweeps,
        "checks": checks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--pose", required=True, type=Path,
                        help="JSON with the measured_start_ticks field in model coordinates")
    parser.add_argument("--pd-id14-lower", type=int, default=1300)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    source = json.loads(args.pose.read_text())
    pose = np.asarray(source["measured_start_ticks"])
    if pose.shape != (16,) or not np.issubdtype(pose.dtype, np.integer):
        parser.error("--pose must contain 16 integer model ticks")
    model, digest = load_hand_model(args.model)
    if source.get("model_sha256", digest) != digest:
        parser.error("pose and MuJoCo model do not match")
    data = json.dumps(build_data(model, digest, pose, args.pd_id14_lower), separators=(",", ":"))
    args.out.write_text(TEMPLATE.read_text().replace("__LEAP_MODEL_DATA__", data.replace("<", "\\u003c")))


if __name__ == "__main__":
    main()

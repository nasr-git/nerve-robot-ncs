"""Realistic (MakeHuman) patient: pose, fit to the arm model, clearances, posed Collada file."""

import os
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import yaml

from nerve_robot.patient_mesh import (PatientMesh, _ray_top, body_collision_from_pose, fit_to_arm,
                                      triangles, write_posed_dae, TABLE_LEG_INSET)
from nerve_robot.vision import arm_from_seed

HERE = os.path.dirname(__file__)
DAE = os.path.join(HERE, "..", "meshes", "patient", "patient.dae")
CFG = yaml.safe_load(open(os.path.join(HERE, "..", "config", "exam_scene.yaml")))
TABLE = CFG["table"]
SEEDS = [0, 3, 7, 11, 14, 25, 40, 89]

pytestmark = pytest.mark.skipif(not os.path.exists(DAE), reason="patient model not installed")


@pytest.fixture(scope="module")
def pm():
    return PatientMesh(DAE)


def posed(pm, seed):
    arm = arm_from_seed(seed)
    pose = pm.solve_pose(arm, TABLE)
    return arm, pose, fit_to_arm(pm, pm.skin(pose), arm)


def test_left_shoulder_reaches_the_elbow(pm):
    for seed in SEEDS:
        arm, pose, _ = posed(pm, seed)
        assert abs(pose["shoulder_gap"]) < 0.005, seed
        assert 5 < pose["lean_deg"] < 38, seed


def test_skin_follows_the_arm_model_at_the_sites(pm):
    for seed in SEEDS:
        arm, pose, X = posed(pm, seed)
        base = pm.meshes[0]
        tris = X[0][base["corner_v"][base["tris"]]]
        for k, p in arm.true_landmarks().items():
            top = _ray_top(tris, p[:2])
            assert top is not None, f"no skin over the {k} site (arm_seed {seed})"
            # the displayed skin may sit a few mm above the model (it is indented by the probe)
            assert -0.002 < top - p[2] < 0.006, f"{k}: {1000 * (top - p[2]):.1f} mm (arm_seed {seed})"


def test_palm_up_and_thumb_towards_the_robot(pm):
    arm, pose, _ = posed(pm, 0)
    P = pose["P"]
    assert P["thumb_02_l"][0] < P["hand_l"][0]          # thumb on the radial side (towards the robot, -x)
    palm = pose["R"]["hand_l"] @ pm.palm_normal("l")
    assert palm[2] > 0.9                                 # palm facing up (supinated)


def test_body_does_not_enter_the_table_and_feet_on_floor(pm):
    edge = TABLE["center"][1] - TABLE["size"][1] / 2
    torso = [pm.names.index(k) for k in ("Root", "pelvis", "spine_01", "spine_02", "spine_03",
                                         "clavicle_l", "clavicle_r", "thigh_l", "thigh_r", "neck_01", "head")]
    for seed in SEEDS:
        arm, pose, X = posed(pm, seed)
        for m, x in zip(pm.meshes, X):
            band = np.isin(m["J"][:, 0], torso) & (x[:, 2] > -0.045) & (x[:, 2] < 0.005)
            if band.any():
                assert x[band][:, 1].max() < edge + 0.005, f"{m['name']} enters the table (arm_seed {seed})"
        lowest = min(x[:, 2].min() for x in X)
        assert -0.735 < lowest < -0.70, f"feet not on the floor ({lowest:.3f})"


def test_legs_clear_of_the_table_legs(pm):
    c, s = np.array(TABLE["center"]), np.array(TABLE["size"])
    legs = [c[:2] + [sx * (s[0] / 2 - TABLE_LEG_INSET), sy * (s[1] / 2 - TABLE_LEG_INSET)]
            for sx in (-1, 1) for sy in (-1, 1)]
    for seed in SEEDS:
        _, _, X = posed(pm, seed)
        v = np.vstack(X)
        v = v[v[:, 2] < -0.045]
        for L in legs:
            assert np.linalg.norm(v[:, :2] - L, axis=1).min() > 0.026, f"table leg hits the patient (arm_seed {seed})"


def test_collision_body_leaves_all_sites_reachable(pm):
    for seed in SEEDS:
        arm, pose, _ = posed(pm, seed)
        parts = {p["name"]: p for p in body_collision_from_pose(pose)}
        for k, site in arm.true_landmarks().items():
            ua = parts["patient_upper_arm"]
            a, b = np.array(ua["start"]), np.array(ua["end"])
            t = np.clip(np.dot(site - a, b - a) / np.dot(b - a, b - a), 0, 1)
            assert np.linalg.norm(site - (a + t * (b - a))) - ua["radius"] > 0.06, f"{k} (arm_seed {seed})"
            hd = parts["patient_head"]
            assert np.linalg.norm(site - np.array(hd["center"])) - max(hd["size"]) / 2 > 0.15


def test_posed_collada_is_valid(pm):
    arm, pose, X = posed(pm, 0)
    with tempfile.TemporaryDirectory() as d:
        path = write_posed_dae(pm, X, d, "p.dae")
        assert os.path.exists(os.path.join(d, "textures"))
        root = ET.parse(path).getroot()
        ns = "{http://www.collada.org/2005/11/COLLADASchema}"
        assert root.find(ns + "library_controllers") is None
        assert root.find(ns + "asset").find(ns + "up_axis").text == "Z_UP"
        assert len(list(root.iter(ns + "instance_geometry"))) == len(pm.meshes)
        for g in root.iter(ns + "geometry"):
            for fa in g.iter(ns + "float_array"):
                v = np.array(fa.text.split(), float)
                assert np.isfinite(v).all() and len(v) == int(fa.get("count"))


def test_coloured_triangles(pm):
    _, _, X = posed(pm, 0)
    tris, cols = triangles(pm, X)
    assert tris.shape[1:] == (3, 3) and cols.shape == tris.shape
    assert len(tris) > 20000 and (cols >= 0).all() and (cols <= 1).all()

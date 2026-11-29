"""Geometry checks for the examination room / seated patient model."""

import os

import numpy as np
import yaml

from nerve_robot.patient_model import (FLOOR_Z, body_collision_shapes, patient_shapes,
                                       room_shapes, skin_mesh)
from nerve_robot.vision import arm_from_seed

CFG = yaml.safe_load(open(os.path.join(os.path.dirname(__file__), "..", "config", "exam_scene.yaml")))
TABLE = CFG["table"]
SEEDS = [0] + list(range(1, 60))


def table_box():
    c, s = np.array(TABLE["center"]), np.array(TABLE["size"])
    return c - s / 2, c + s / 2


def sample_shape(sh, n=400):
    """Points on the surface of a shape (for intersection tests)."""
    rng = np.random.default_rng(0)
    if sh["type"] == "cylinder":
        a, b = np.array(sh["start"]), np.array(sh["end"])
        d = (b - a) / np.linalg.norm(b - a)
        t = np.cross(d, [0, 0, 1.0])
        t = t / np.linalg.norm(t) if np.linalg.norm(t) > 1e-6 else np.array([1.0, 0, 0])
        w = np.cross(d, t)
        f, q = rng.uniform(0, 1, n), rng.uniform(0, 2 * np.pi, n)
        return a + np.outer(f, b - a) + sh["radius"] * (np.outer(np.cos(q), t) + np.outer(np.sin(q), w))
    c, s, yaw = np.array(sh["center"]), np.array(sh["size"]) / 2, sh["yaw"]
    if sh["type"] == "box":
        p = rng.uniform(-1, 1, (n, 3)) * s
    else:
        v = rng.normal(size=(n, 3))
        p = v / np.linalg.norm(v, axis=1, keepdims=True) * s
    R = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    return p @ R.T + c


def inside(pts, lo, hi, margin=0.0):
    return np.all((pts > lo - margin) & (pts < hi + margin), axis=1)


def test_body_does_not_cut_through_the_table_top():
    lo, hi = table_box()
    for seed in SEEDS:
        arm = arm_from_seed(seed)
        for sh in patient_shapes(arm, TABLE):
            if sh["name"] in ("upper_arm_l", "elbow_l"):
                continue          # the examined arm rests on the table by design
            pts = sample_shape(sh)
            assert not inside(pts, lo, hi).any(), f"{sh['name']} cuts the table (arm_seed {seed})"


def test_body_clear_of_table_legs():
    legs = [s for s in room_shapes(TABLE) if s["name"].startswith("table_leg")]
    for seed in SEEDS:
        for sh in patient_shapes(arm_from_seed(seed), TABLE):
            pts = sample_shape(sh)
            for leg in legs:
                c, s = np.array(leg["center"]), np.array(leg["size"]) / 2
                assert not inside(pts, c - s, c + s).any(), f"{sh['name']} hits {leg['name']} (arm_seed {seed})"


def test_feet_on_the_floor_and_head_above_table():
    for seed in SEEDS:
        sh = {s["name"]: s for s in patient_shapes(arm_from_seed(seed), TABLE)}
        assert abs(sh["foot_l"]["center"][2] - FLOOR_Z - 0.03) < 1e-9
        assert sh["head"]["center"][2] > 0.3


def test_collision_body_leaves_the_elbow_site_reachable():
    for seed in SEEDS:
        arm = arm_from_seed(seed)
        elbow_site = arm.true_landmarks()["elbow"]
        for sh in body_collision_shapes(arm, TABLE):
            pts = sample_shape(sh, 2000)
            d = np.linalg.norm(pts[:, :2] - elbow_site[:2], axis=1)
            low = pts[:, 2] < elbow_site[2] + 0.15          # near probe height
            assert (d[low] > 0.07).all(), f"{sh['name']} too close to elbow site (arm_seed {seed})"


def test_skin_mesh_matches_the_arm_model():
    arm = arm_from_seed(0)
    tri = skin_mesh(arm)
    assert tri.shape[1:] == (3, 3) and len(tri) > 1000
    sites = arm.true_landmarks()
    top = tri.reshape(-1, 3)
    for k, p in sites.items():
        near = np.linalg.norm(top[:, :2] - p[:2], axis=1) < 0.01
        assert near.any(), f"no skin under the {k} site"
        assert abs(top[near, 2].max() - p[2]) < 0.006

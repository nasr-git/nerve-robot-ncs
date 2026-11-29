"""Tests for the camera landmark detection and the shared arm model (no ROS needed).

Run:  cd src/nerve_robot && python3 -m pytest -q test/
"""

import numpy as np
import pytest

from nerve_robot.vision import (SITES, arm_from_seed, collision_primitives, detect_landmarks,
                                localisation_errors, render_rgbd, skin_height_world)


@pytest.mark.parametrize("seed", [0, 1, 2, 5, 8])
def test_landmarks_within_8mm(seed):
    arm = arm_from_seed(seed)
    img, dep = render_rgbd(arm, rng=np.random.default_rng(seed + 12345))
    det = detect_landmarks(img, dep, draw=False)
    assert det.ok, det.message
    err = localisation_errors(det, arm)
    for k in SITES:
        assert err[k] < 8.0, f"{k}: {err[k]:.1f} mm"


def test_apb_on_thumb_side():
    arm = arm_from_seed(0)
    img, dep = render_rgbd(arm, rng=np.random.default_rng(1))
    det = detect_landmarks(img, dep, draw=False)
    _, ya = arm.world_to_arm(det.points["apb"][0], det.points["apb"][1])
    assert ya > 0.01        # radial (thumb) side is +y in the arm frame


@pytest.mark.parametrize("seed", [0, 3, 7])
def test_collision_shapes_below_skin_at_sites(seed):
    """The probe must be able to reach the skin: no obstacle above a site."""
    arm = arm_from_seed(seed)
    for k, p in arm.true_landmarks().items():
        skin = skin_height_world(arm, p[0], p[1])
        for prim in collision_primitives(arm):
            if prim["type"] != "cylinder":
                continue
            a, b = np.array(prim["start"]), np.array(prim["end"])
            u = (b - a) / np.linalg.norm(b - a)
            t = np.clip(np.dot(np.array([p[0], p[1], a[2]]) - a, u), 0, np.linalg.norm(b - a))
            c = a + t * u
            d = np.hypot(p[0] - c[0], p[1] - c[1])
            if d < prim["radius"]:
                top = c[2] + np.sqrt(prim["radius"] ** 2 - d ** 2)
                assert top < skin, f"{k}: obstacle top {top:.4f} above skin {skin:.4f}"

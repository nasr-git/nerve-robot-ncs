"""Live exam display logic (no ROS needed)."""

import json
import os

import numpy as np
import yaml

from nerve_robot.exam_live import LiveState
from nerve_robot.patient_model import (electrode_positions, equipment_shapes, headbox_pose,
                                       monitor_frame, probe_shapes)
from nerve_robot.vision import arm_from_seed

CFG = yaml.safe_load(open(os.path.join(os.path.dirname(__file__), "..", "config", "exam_scene.yaml")))
TABLE = CFG["table"]


def make_live():
    arm = arm_from_seed(0)
    live = LiveState(monitor_frame(TABLE), [0.45, 0.0, 0.4])
    sites = {k: {"position": v.tolist()} for k, v in arm.true_landmarks().items()}
    live.on_sites(json.dumps({"sites": sites}))
    return live


def trace(site, mA=18.0):
    t = np.arange(400) / 20000.0
    sig = 8.0 * np.exp(-((t - 0.006) / 0.0015) ** 2)
    return json.dumps({"site": site, "fs": 20000.0, "stim_index": 40, "signal_mv": sig.tolist(),
                       "intensity_ma": mA, "supramaximal": True})


def test_status_follows_the_exam():
    live = make_live()
    assert "Ready" in live.status(0)[0]
    live.on_state(json.dumps({"state": "running", "site": None}), 1)
    live.on_state(json.dumps({"state": "running", "site": "wrist"}), 2)
    assert live.status(2)[0].startswith("Moving to wrist")
    live.on_contact(json.dumps({"site": "wrist", "force": 2.1}), 3)
    assert "contact, 2.1 N" in live.status(3.5)[0]
    live.on_state(json.dumps({"state": "awaiting_approval", "site": "wrist"}), 4)
    assert "approval" in live.status(4.2)[0]
    live.on_trace(trace("wrist"), 5)
    assert "Stimulating wrist (S1): 18 mA" in live.status(5.5)[0]
    live.on_state(json.dumps({"state": "finished", "site": None}), 20)
    assert "finished" in live.status(20)[0]


def test_ring_flash_and_done_markers():
    live = make_live()
    live.on_state(json.dumps({"state": "running", "site": "wrist"}), 0)
    sh = live.shapes(0.2)
    assert sh["ring"] is not None and sh["spark"] is None
    live.on_trace(trace("wrist"), 1.0)
    assert live.shapes(1.2)["spark"] is not None
    assert live.shapes(2.5)["spark"] is None
    live.on_state(json.dumps({"state": "running", "site": "elbow"}), 3)
    sh = live.shapes(3.1)
    assert sh["done_wrist"] is not None and sh["done_elbow"] is None
    assert set(sh) == set(LiveState.slots())


def test_traces_drawn_inside_the_screen():
    live = make_live()
    live.on_trace(trace("wrist", 18), 1)
    live.on_trace(trace("elbow", 22), 2)
    m = monitor_frame(TABLE)
    c, rt, up = np.array(m["center"]), np.array(m["right"]), np.array(m["up"])
    for ch in ("wrist", "elbow"):
        pts = np.array(live.shapes(3)[f"trace_{ch}"]["points"]) - c
        assert (np.abs(pts @ rt) <= m["width"] / 2 + 1e-9).all()
        assert (np.abs(pts @ up) <= m["height"] / 2 + 1e-9).all()
    up_w = np.array(live.shapes(3)["trace_wrist"]["points"]) @ up
    up_e = np.array(live.shapes(3)["trace_elbow"]["points"]) @ up
    assert up_w.min() > up_e.max()                      # wrist on the upper channel


def test_new_exam_clears_previous_results():
    live = make_live()
    live.on_trace(trace("wrist"), 1)
    live.on_state(json.dumps({"state": "finished", "site": None}), 2)
    live.on_state(json.dumps({"state": "running", "site": None}), 3)
    assert live.shapes(10)["trace_wrist"] is None and not live.done


def test_equipment_stays_on_the_table_and_electrodes_on_the_skin():
    c, s = np.array(TABLE["center"]), np.array(TABLE["size"])
    for seed in [0] + list(range(1, 60)):
        arm = arm_from_seed(seed)
        hb = np.array(headbox_pose(arm))
        assert (np.abs(hb[:2] - c[:2]) < s[:2] / 2 - 0.06).all(), f"head-box off the table (arm_seed {seed})"
        for k, e in electrode_positions(arm).items():
            xa, ya = e["arm_xy"]
            assert arm.surface_height(np.array(xa), np.array(ya)) > 0.005, f"{k} electrode off the skin"
        assert any(sh["name"] == "lead_active" for sh in equipment_shapes(arm, TABLE))


def test_probe_tip_at_the_contact_point():
    tips = [np.array(sh["center"]) for sh in probe_shapes() if sh["name"].endswith("_tip")]
    assert len(tips) == 2
    for t in tips:   # link8 -> TCP 0.1034 m, probe tip 25 mm further
        assert abs(t[2] + 0.002 - 0.1284) < 0.002


def test_no_spaces_in_any_rviz_text():
    from nerve_robot.exam_live import rviz_text
    from nerve_robot.patient_model import support_shapes
    assert rviz_text("Wrist (stim S1)") == "Wrist(stim-S1)"
    assert rviz_text("Stimulating wrist (S1): 18 mA") == "Stimulating_wrist(S1):18mA"
    live = make_live()
    live.on_trace(trace("wrist"), 1)
    live.on_state(json.dumps({"state": "running", "site": "elbow"}), 2)
    texts = [s["text"] for s in live.shapes(2.5).values() if s and s["type"] == "text"]
    arm = arm_from_seed(0)
    texts += [s["text"] for s in equipment_shapes(arm, TABLE) + support_shapes(CFG) if s["type"] == "text"]
    texts += [CFG["sites"][k]["label"] for k in CFG["sites"]]
    assert texts and all(" " not in rviz_text(t) for t in texts)


def test_supports_hold_robot_and_camera_and_stay_clear():
    from nerve_robot.patient_model import cart_position, support_shapes
    sh = {s["name"]: s for s in support_shapes(CFG)}
    plate = sh["robot_plate"]
    assert abs(plate["center"][2] + plate["size"][2] / 2 + 0.002) < 1e-9      # top just under the robot base
    cam = CFG["camera"]["position"]
    assert np.allclose(sh["camstand_drop"]["end"][:2], cam[:2])
    pole = np.array(sh["camstand_pole"]["start"][:2])
    tx = TABLE["center"][0] + TABLE["size"][0] / 2
    assert pole[0] > tx + 0.1                                                 # beyond the table
    cx, cy = cart_position(TABLE)
    assert abs(pole[1] - cy) > 0.26 + 0.03                                    # clear of the cart

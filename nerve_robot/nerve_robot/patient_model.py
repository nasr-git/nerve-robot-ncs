"""Visual model of the examination room: table with legs, chair, floor and a
seated patient whose forearm is the parametric ForearmModel (vision.py).

Pure geometry (numpy only), so it can be tested without ROS. scene_node turns
the shapes into RViz markers (/exam/patient_markers) and, optionally, into
MoveIt collision objects for the body.

Posture: the patient sits on a chair at the end of the table (robot base frame
-y side), facing along the forearm, with the forearm supinated on the table.
The model's thumb (radial side, arm +y) points towards the robot, which for a
patient seated there is the LEFT arm. The right arm rests on the lap.

Patient frame P: origin at the elbow crease at table level,
  u = along the forearm (towards the hand)
  v = arm +y (radial side = patient's left)
  z = up
"""

from typing import Dict, List, Optional

import numpy as np

from nerve_robot.vision import ForearmModel

FLOOR_Z = -0.72          # table top is at z = 0 (robot base level), standard table height
TABLE_LEG_INSET = 0.03   # same value as patient_mesh (legs clear of the patient's knees)

SKIN = (0.93, 0.76, 0.65)
GOWN = (0.55, 0.72, 0.86)       # light blue hospital gown
TROUSERS = (0.25, 0.28, 0.33)
SHOES = (0.12, 0.12, 0.12)
HAIR = (0.20, 0.14, 0.10)
WOOD = (0.82, 0.70, 0.52)
METAL = (0.55, 0.57, 0.60)
CHAIR = (0.30, 0.34, 0.40)
FLOOR = (0.88, 0.88, 0.86)


class PatientFrame:
    """Body frame of the seated patient. The body stays square to the table
    (u = +y of the base frame) and follows the elbow, but is kept clear of the
    table edge and legs; only the examined upper arm stretches to the elbow."""

    def __init__(self, arm: ForearmModel, table_cfg: Optional[Dict] = None):
        self.arm = arm
        self.u = np.array([0.0, 1.0, 0.0])
        self.v = np.array([-1.0, 0.0, 0.0])
        self.yaw = float(np.pi / 2)
        ox, oy = float(arm.elbow_xy[0]), float(arm.elbow_xy[1])
        if table_cfg is not None:
            edge_y = table_cfg["center"][1] - table_cfg["size"][1] / 2
            leg_x = table_cfg["center"][0] + table_cfg["size"][0] / 2 - 0.05
            oy = min(oy, edge_y + 0.20)          # torso front >= 4.5 cm behind the table edge
            ox = min(ox, leg_x - 0.355)          # right thigh clear of the table leg
        self.o = np.array([ox, oy, arm.table_z])

    def p(self, a, b, c) -> List[float]:
        return (self.o + a * self.u + b * self.v + np.array([0, 0, c])).tolist()


def examined_elbow(arm: ForearmModel) -> List[float]:
    """Back of the examined elbow, resting on the table (arm frame -3 cm)."""
    return arm.arm_to_world(np.array(-0.03), np.array(0.0), np.array(0.032)).tolist()


def _box(name, center, size, yaw, color):
    return {"type": "box", "name": name, "center": center, "size": list(size), "yaw": yaw, "color": color}


def _ellipsoid(name, center, size, yaw, color):
    return {"type": "ellipsoid", "name": name, "center": center, "size": list(size), "yaw": yaw, "color": color}


def _cyl(name, start, end, radius, color):
    return {"type": "cylinder", "name": name, "start": start, "end": end, "radius": float(radius), "color": color}


def room_shapes(table_cfg: Dict) -> List[Dict]:
    """Table top (same box as the collision object), four legs and the floor."""
    size, center = table_cfg["size"], table_cfg["center"]
    top_z = center[2] + size[2] / 2
    bottom_z = center[2] - size[2] / 2
    shapes = [_box("table_top", list(center), size, 0.0, WOOD)]
    leg_h = bottom_z - FLOOR_Z
    for sx in (-1, 1):
        for sy in (-1, 1):
            x = center[0] + sx * (size[0] / 2 - TABLE_LEG_INSET)
            y = center[1] + sy * (size[1] / 2 - TABLE_LEG_INSET)
            shapes.append(_box(f"table_leg_{sx}_{sy}", [x, y, FLOOR_Z + leg_h / 2],
                               (0.05, 0.05, leg_h), 0.0, METAL))
    shapes.append(_box("floor", [center[0] + 0.1, center[1] - 0.4, FLOOR_Z - 0.005],
                       (2.6, 3.0, 0.01), 0.0, FLOOR))
    assert top_z < 0.01
    return shapes


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _limb(s, name, a, b, r_sleeve, r_skin, sleeve_frac, sleeve_color):
    """Arm segment with a sleeve over the first part and bare skin after it."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = a + sleeve_frac * (b - a)
    s.append(_cyl(name + "_sleeve", a.tolist(), m.tolist(), r_sleeve, sleeve_color))
    s.append(_cyl(name + "_skin", (m - 0.01 * _unit(b - a)).tolist(), b.tolist(), r_skin, SKIN))


def _hand(s, name, wrist, direction, side, yaw):
    """Relaxed hand: palm + four fingers + thumb, lying palm down."""
    d = _unit(direction)
    w = _unit(np.cross([0, 0, 1.0], d))            # across the hand
    wrist = np.asarray(wrist, float)
    palm_c = wrist + 0.045 * d
    s.append(_ellipsoid(name + "_palm", palm_c.tolist(), (0.09, 0.08, 0.028),
                        float(np.arctan2(d[1], d[0])), SKIN))
    for k, off in enumerate((-0.027, -0.009, 0.009, 0.027)):
        base = palm_c + 0.04 * d + off * w
        length = (0.055, 0.068, 0.072, 0.066)[k]
        tip = base + length * d - np.array([0, 0, 0.008])
        s.append(_cyl(f"{name}_finger{k}", base.tolist(), tip.tolist(), 0.0085, SKIN))
    tb = palm_c + 0.01 * d + side * 0.04 * w
    tt = tb + 0.05 * _unit(d + side * 0.8 * w)
    s.append(_cyl(name + "_thumb", tb.tolist(), tt.tolist(), 0.01, SKIN))


def patient_shapes(arm: ForearmModel, table_cfg: Optional[Dict] = None) -> List[Dict]:
    """Body of the seated patient (the examined forearm and hand are the skin mesh)."""
    P = PatientFrame(arm, table_cfg)
    yw = P.yaw
    seat_z = FLOOR_Z + 0.46                       # top of the chair seat
    sh_l = (-0.27, 0.00, 0.19)                    # left shoulder (examined arm)
    sh_r = (-0.27, -0.38, 0.19)
    tc = (-0.37, -0.19)                           # torso centre (u, v)
    s = []
    # chair
    s.append(_box("chair_seat", P.p(tc[0] - 0.07, tc[1], seat_z - 0.02), (0.40, 0.46, 0.04), yw, CHAIR))
    s.append(_box("chair_back", P.p(tc[0] - 0.25, tc[1], seat_z + 0.27), (0.04, 0.46, 0.50), yw, CHAIR))
    for a in (-0.16, 0.16):
        for b in (-0.20, 0.20):
            s.append(_cyl(f"chair_leg_{a}_{b}", P.p(tc[0] - 0.07 + a, tc[1] + b, FLOOR_Z),
                          P.p(tc[0] - 0.07 + a, tc[1] + b, seat_z - 0.04), 0.015, METAL))
    # trunk: chest, waist, pelvis
    s.append(_ellipsoid("pelvis", P.p(tc[0] - 0.02, tc[1], seat_z + 0.09), (0.26, 0.38, 0.20), yw, TROUSERS))
    s.append(_ellipsoid("waist", P.p(tc[0] - 0.005, tc[1], -0.08), (0.24, 0.35, 0.30), yw, GOWN))
    s.append(_ellipsoid("chest", P.p(tc[0], tc[1], 0.09), (0.24, 0.41, 0.33), yw, GOWN))
    s.append(_cyl("neck", P.p(tc[0], tc[1], 0.22), P.p(tc[0], tc[1], 0.33), 0.048, SKIN))
    # head with a simple face (the patient faces +u, along the examined arm)
    hc = (tc[0] + 0.01, tc[1], 0.42)
    s.append(_ellipsoid("head", P.p(*hc), (0.18, 0.155, 0.22), yw, SKIN))
    s.append(_ellipsoid("hair", P.p(hc[0] - 0.02, hc[1], 0.455), (0.185, 0.165, 0.17), yw, HAIR))
    for sg in (-1, 1):
        s.append(_ellipsoid(f"eye_{sg}", P.p(hc[0] + 0.078, hc[1] + sg * 0.033, 0.44), (0.012, 0.018, 0.012), yw, (0.12, 0.10, 0.09)))
        s.append(_box(f"brow_{sg}", P.p(hc[0] + 0.075, hc[1] + sg * 0.034, 0.462), (0.008, 0.03, 0.006), yw, HAIR))
        s.append(_ellipsoid(f"ear_{sg}", P.p(hc[0], hc[1] + sg * 0.079, 0.42), (0.03, 0.02, 0.05), yw, SKIN))
    s.append(_ellipsoid("nose", P.p(hc[0] + 0.092, hc[1], 0.414), (0.03, 0.022, 0.04), yw, (0.90, 0.70, 0.60)))
    s.append(_box("mouth", P.p(hc[0] + 0.082, hc[1], 0.375), (0.006, 0.038, 0.007), yw, (0.65, 0.35, 0.35)))
    for n, sh in (("shoulder_l", sh_l), ("shoulder_r", sh_r)):
        s.append(_ellipsoid(n, P.p(*sh), (0.11, 0.12, 0.10), yw, GOWN))
    # examined (left) arm: short gown sleeve, then bare skin down to the elbow on the table
    elbow = examined_elbow(arm)
    _limb(s, "upper_arm_l", P.p(*sh_l), elbow, 0.046, 0.037, 0.5, GOWN)
    s.append(_ellipsoid("elbow_l", elbow, (0.075, 0.075, 0.065), float(arm.yaw), SKIN))
    # right arm resting on the right thigh
    el_r = np.array(P.p(-0.36, -0.40, -0.08))
    wr_r = np.array(P.p(-0.20, -0.26, seat_z + 0.17))
    _limb(s, "upper_arm_r", P.p(*sh_r), el_r.tolist(), 0.046, 0.037, 0.5, GOWN)
    s.append(_cyl("forearm_r", el_r.tolist(), wr_r.tolist(), 0.031, SKIN))
    _hand(s, "hand_r", wr_r, wr_r - el_r + np.array([0, 0, -(wr_r - el_r)[2]]), 1.0, yw)
    # legs: thighs under the table, shins to the floor
    for n, b in (("l", -0.08), ("r", -0.23)):   # clear of the table legs
        hip = (tc[0] - 0.02, b, seat_z + 0.08)
        knee = (-0.02, b, seat_z + 0.08)
        foot = (0.02, b, FLOOR_Z + 0.05)
        s.append(_cyl(f"thigh_{n}", P.p(*hip), P.p(*knee), 0.07, TROUSERS))
        s.append(_ellipsoid(f"knee_{n}", P.p(*knee), (0.13, 0.13, 0.13), yw, TROUSERS))
        s.append(_cyl(f"shin_{n}", P.p(*knee), P.p(*foot), 0.05, TROUSERS))
        s.append(_box(f"foot_{n}", P.p(foot[0] + 0.06, b, FLOOR_Z + 0.03), (0.26, 0.10, 0.06), yw, SHOES))
    return s


# ---------------------------------------------------------------- clinical equipment
ELECTRODE_FOAM = (0.96, 0.96, 0.96)
LEAD_COLORS = {"active": (0.85, 0.10, 0.10), "reference": (0.10, 0.10, 0.10), "ground": (0.10, 0.60, 0.20)}
CART_X_GAP = 0.22          # cart stands this far beyond the far table edge


def _skin_point(arm, xa, ya, dz=0.0, skin_top=None):
    h = float(arm.surface_height(np.array(xa), np.array(ya)))
    if skin_top is not None:
        h = max(h, skin_top(xa, ya))
    return arm.arm_to_world(np.array(xa), np.array(ya), np.array(h + dz)).tolist()


def chair_shapes(hip_c) -> List[Dict]:
    """Chair under the posed (realistic) patient: seat below the hips, back behind."""
    x, y = float(hip_c[0]), float(hip_c[1])
    seat_z = FLOOR_Z + 0.46
    s = [_box("chair_seat", [x, y - 0.03, seat_z - 0.02], (0.46, 0.42, 0.04), 0.0, CHAIR),
         _box("chair_back", [x, y - 0.27, seat_z + 0.27], (0.46, 0.04, 0.50), 0.0, CHAIR)]
    for dx in (-0.20, 0.20):
        for dy in (-0.22, 0.16):
            s.append(_cyl(f"chair_leg_{dx}_{dy}", [x + dx, y - 0.03 + dy, FLOOR_Z],
                          [x + dx, y - 0.03 + dy, seat_z - 0.04], 0.015, METAL))
    return s


def electrode_positions(arm: ForearmModel, skin_top=None) -> Dict[str, Dict]:
    """Recording set-up of a median motor study (belly-tendon montage):
    active electrode on the APB belly, reference on the thumb, ground on the palm."""
    L = arm.length
    xa_ref = L + 0.075
    ya_ref = float(arm.half_width(np.array(xa_ref))) + 0.002 + 0.25 * (xa_ref - L - 0.02)
    spots = {"active": (L + 0.035, 0.022, 0.009), "reference": (xa_ref, ya_ref, 0.008),
             "ground": (L + 0.065, -0.018, 0.012)}
    return {k: {"arm_xy": (xa, ya), "position": _skin_point(arm, xa, ya, 0.0015, skin_top), "radius": r}
            for k, (xa, ya, r) in spots.items()}


def _smooth(points, n=12):
    """Catmull-Rom spline through the points (for cables)."""
    P = np.asarray(points, float)
    P = np.vstack([P[0], P, P[-1]])
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for t in np.linspace(0, 1, n, endpoint=False):
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
                              + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(P[-2])
    return np.array(out)


def headbox_pose(arm: ForearmModel):
    """Amplifier head-box on the table, beyond the fingertips on the ulnar side."""
    L = arm.length
    return arm.arm_to_world(np.array(L + 0.30), np.array(-0.10), np.array(0.0175)).tolist()


def cart_position(table_cfg: Dict):
    c, s = table_cfg["center"], table_cfg["size"]
    return [c[0] + s[0] / 2 + CART_X_GAP, c[1] + 0.10]


def monitor_frame(table_cfg: Dict) -> Dict:
    """Screen of the NCS machine on the cart, facing the robot and the patient."""
    cx, cy = cart_position(table_cfg)
    n = _unit([-1.0, -0.5, 0.0])                         # screen normal (towards the viewer)
    right = np.cross(-n, [0, 0, 1.0])                    # viewer's right
    centre = np.array([cx, cy, 0.33]) + 0.022 * n
    return {"center": centre.tolist(), "normal": n.tolist(), "right": right.tolist(),
            "up": [0.0, 0.0, 1.0], "width": 0.42, "height": 0.27,
            "yaw": float(np.arctan2(n[1], n[0]))}


def equipment_shapes(arm: ForearmModel, table_cfg: Dict, skin_top=None) -> List[Dict]:
    """Towel under the forearm, recording electrodes with their leads, the
    amplifier head-box and the NCS machine on a cart. skin_top(xa, ya), if given,
    is the height of the displayed skin (realistic patient mesh) above the table."""
    s = []
    L = arm.length
    yaw = float(arm.yaw)
    # towel under the forearm and hand
    tw = arm.arm_to_world(np.array(L / 2 + 0.03), np.array(0.0), np.array(0.003)).tolist()
    s.append(_box("towel", tw, (L + 0.20, 0.16, 0.006), yaw, (0.97, 0.97, 0.99)))
    # electrodes
    el = electrode_positions(arm, skin_top)
    for k, e in el.items():
        top = np.array(e["position"])
        s.append(_cyl(f"electrode_{k}", (top - [0, 0, 0.0015]).tolist(), (top + [0, 0, 0.0015]).tolist(),
                      e["radius"], ELECTRODE_FOAM))
        s.append(_ellipsoid(f"snap_{k}", (top + [0, 0, 0.002]).tolist(), (0.007, 0.007, 0.005), 0.0,
                            LEAD_COLORS[k]))
    # head-box and leads (lying on the hand/table, routed around the fingers)
    hb = np.array(headbox_pose(arm))
    s.append(_box("headbox", hb.tolist(), (0.10, 0.075, 0.035), yaw, (0.20, 0.22, 0.26)))
    routes = {   # around the fingertips (the realistic hand has full-length fingers)
        "active": [(L + 0.035, 0.022), (L + 0.03, 0.075), (L + 0.20, 0.09), (L + 0.255, 0.0), (L + 0.255, -0.085)],
        "reference": [None, (L + 0.10, 0.095), (L + 0.215, 0.08), (L + 0.262, -0.01), (L + 0.262, -0.10)],
        "ground": [(L + 0.065, -0.018), (L + 0.08, -0.07), (L + 0.17, -0.10), (L + 0.255, -0.115)],
    }
    routes["reference"][0] = el["reference"]["arm_xy"]
    for k, pts in routes.items():
        xyz = []
        for i, (xa, ya) in enumerate(pts):
            h = float(arm.surface_height(np.array(xa), np.array(ya)))
            if skin_top is not None:
                h = max(h, skin_top(xa, ya))
            dz = 0.004 if i == 0 else 0.009
            xyz.append(arm.arm_to_world(np.array(xa), np.array(ya), np.array(max(h + dz, 0.009))))
        s.append({"type": "line", "name": f"lead_{k}", "points": _smooth(xyz).tolist(),
                  "width": 0.003, "color": LEAD_COLORS[k]})
    # NCS machine on a cart beyond the far edge of the table
    cx, cy = cart_position(table_cfg)
    grey, dark = (0.80, 0.82, 0.85), (0.18, 0.19, 0.22)
    for sx in (-1, 1):
        for sy in (-1, 1):
            s.append(_ellipsoid(f"cart_wheel_{sx}_{sy}", [cx + sx * 0.2, cy + sy * 0.22, FLOOR_Z + 0.035],
                                (0.07, 0.07, 0.07), 0.0, dark))
    s.append(_box("cart_base", [cx, cy, FLOOR_Z + 0.09], (0.48, 0.52, 0.04), 0.0, grey))
    s.append(_cyl("cart_pole", [cx, cy, FLOOR_Z + 0.11], [cx, cy, -0.06], 0.025, METAL))
    s.append(_box("cart_shelf", [cx, cy, -0.045], (0.48, 0.52, 0.03), 0.0, grey))
    s.append(_box("ncs_machine", [cx + 0.03, cy, 0.02], (0.34, 0.42, 0.10), 0.0, (0.90, 0.91, 0.93)))
    for i, col in enumerate(((0.85, 0.1, 0.1), (0.95, 0.75, 0.1), (0.2, 0.5, 0.9))):
        s.append(_cyl(f"ncs_knob_{i}", [cx - 0.14, cy - 0.12 + 0.06 * i, 0.03], [cx - 0.152, cy - 0.12 + 0.06 * i, 0.03],
                      0.012, col))
    s.append(_cyl("monitor_stand", [cx + 0.05, cy, 0.07], [cx + 0.05, cy, 0.20], 0.02, METAL))
    mf = monitor_frame(table_cfg)
    mc = np.array(mf["center"]) - 0.022 * np.array(mf["normal"])
    s.append(_box("monitor", mc.tolist(), (0.035, 0.46, 0.31), mf["yaw"], dark))
    s.append(_box("screen", (np.array(mf["center"]) - 0.003 * np.array(mf["normal"])).tolist(),
                  (0.004, mf["width"], mf["height"]), mf["yaw"], (0.02, 0.03, 0.05)))
    s.append({"type": "text", "name": "ncs_label", "position": [cx, cy, 0.53], "text": "NCS/EMG",
              "size": 0.035, "color": (0.15, 0.15, 0.15)})
    # trunk cable: head-box -> table edge -> machine
    edge_x = table_cfg["center"][0] + table_cfg["size"][0] / 2
    trunk = [hb + [0.05, 0, 0], [edge_x - 0.03, hb[1], 0.01], [edge_x + 0.02, hb[1], -0.12],
             [cx - 0.08, cy - 0.05, -0.20], [cx - 0.10, cy, 0.0]]
    s.append({"type": "line", "name": "trunk_cable", "points": _smooth(trunk).tolist(),
              "width": 0.006, "color": (0.15, 0.15, 0.15)})
    return s


def probe_shapes() -> List[Dict]:
    """Bipolar stimulator held by the robot, in the panda_link8 frame
    (z out of the flange; TCP between the fingertips at 0.1034 m, probe tip 25 mm below)."""
    d = np.array([np.cos(-np.pi / 4), np.sin(-np.pi / 4), 0.0])      # finger axis of the Panda hand
    s = [_cyl("probe_handle", [0, 0, 0.060], [0, 0, 0.116], 0.009, (0.93, 0.93, 0.95)),
         _cyl("probe_collar", [0, 0, 0.100], [0, 0, 0.116], 0.0115, (0.2, 0.45, 0.85))]
    for sign, col, nm in ((1, (0.85, 0.1, 0.1), "cathode"), (-1, (0.1, 0.1, 0.1), "anode")):
        base = sign * 0.0115 * d + [0, 0, 0.116]
        tip = sign * 0.0115 * d + [0, 0, 0.1269]
        s.append(_cyl(f"probe_{nm}", base.tolist(), tip.tolist(), 0.0028, (0.75, 0.75, 0.78)))
        s.append(_ellipsoid(f"probe_{nm}_tip", tip.tolist(), (0.0065, 0.0065, 0.004), 0.0, col))
    return s


def body_collision_shapes(arm: ForearmModel, table_cfg: Optional[Dict] = None) -> List[Dict]:
    """Conservative collision shapes for the body (not the examined forearm,
    which scene_node already adds). The upper arm starts 9 cm behind the elbow
    crease so the probe can still reach the elbow stimulation site."""
    P = PatientFrame(arm, table_cfg)
    tc = (-0.37, -0.19)
    sh = np.array(P.p(-0.27, 0.0, 0.20))
    el = np.array(examined_elbow(arm))
    start = el + 0.09 / np.linalg.norm(sh - el) * (sh - el) + np.array([0, 0, 0.03])
    return [
        _box("patient_torso", P.p(tc[0], tc[1], 0.05), (0.24, 0.40, 0.50), P.yaw, GOWN),
        _box("patient_head", P.p(tc[0], tc[1], 0.42), (0.20, 0.18, 0.26), P.yaw, SKIN),
        _cyl("patient_upper_arm", start.tolist(), sh.tolist(), 0.04, GOWN),
    ]


def skin_mesh(arm: ForearmModel, du: float = 0.006, dv: float = 0.004):
    """Triangle list (n, 3, 3) of the top skin surface of the examined forearm,
    hand and thumb, from the same height map the camera and force sensor use.
    Each triangle also gets a side wall down to the table where the skin ends."""
    L = arm.length
    xa = np.arange(-0.04, L + arm.palm_len + 1e-9, du)
    ya = np.arange(-0.07, 0.07 + 1e-9, dv)
    X, Y = np.meshgrid(xa, ya, indexing="ij")
    Hm = arm.surface_height(X, Y)
    on = Hm > 0.0015
    pts = arm.arm_to_world(X, Y, Hm)
    tris = []
    nx, ny = X.shape
    for i in range(nx - 1):
        for j in range(ny - 1):
            q = (on[i, j], on[i + 1, j], on[i + 1, j + 1], on[i, j + 1])
            if all(q):
                a, b, c, d = pts[i, j], pts[i + 1, j], pts[i + 1, j + 1], pts[i, j + 1]
                tris += [(a, b, c), (a, c, d)]
    # side walls along the outline (skin edge -> table)
    for i in range(nx):
        for j in range(ny - 1):
            if on[i, j] != on[i, j + 1]:
                k = j if on[i, j] else j + 1
                p = pts[i, k]
                if i + 1 < nx and on[i + 1, k]:
                    p2 = pts[i + 1, k]
                    p0, p20 = p.copy(), p2.copy()
                    p0[2] = arm.table_z
                    p20[2] = arm.table_z
                    tris += [(p, p2, p20), (p, p20, p0)]
    return np.array(tris)


def support_shapes(cfg: Dict) -> List[Dict]:
    """What holds the robot and the camera: a pedestal under the Panda base (its base
    is at the table-top height, just behind the table) and a floor stand with a boom
    carrying the overhead RGB-D camera."""
    table = cfg["table"]
    dark, light, metal = (0.24, 0.26, 0.29), (0.78, 0.80, 0.83), METAL
    top = -0.002                                  # just under the robot base (z = 0)
    s = [_box("robot_pedestal", [-0.10, 0.0, (FLOOR_Z + top) / 2], (0.26, 0.30, top - FLOOR_Z), 0.0, dark),
         _box("robot_plate", [-0.10, 0.0, top - 0.01], (0.30, 0.34, 0.02), 0.0, light),
         _box("pedestal_foot", [-0.10, 0.0, FLOOR_Z + 0.015], (0.42, 0.46, 0.03), 0.0, dark)]
    cam = cfg.get("camera", {}).get("position")
    if cam is None:
        return s
    cx, cy, cz = (float(v) for v in cam)
    px = table["center"][0] + table["size"][0] / 2 + 0.20     # beyond the far edge of the table
    py = cy - 0.30                                             # clear of the NCS cart
    bz = cz + 0.15                                             # boom height above the camera
    s += [_box("camstand_foot", [px, py, FLOOR_Z + 0.015], (0.36, 0.36, 0.03), 0.0, dark),
          _cyl("camstand_pole", [px, py, FLOOR_Z + 0.03], [px, py, bz + 0.02], 0.022, metal),
          _ellipsoid("camstand_clamp", [px, py, bz], (0.06, 0.06, 0.06), 0.0, dark),
          _cyl("camstand_boom", [px, py, bz], [cx, cy, bz], 0.018, metal),
          _ellipsoid("camstand_joint", [cx, cy, bz], (0.045, 0.045, 0.045), 0.0, dark),
          _cyl("camstand_drop", [cx, cy, bz], [cx, cy, cz + 0.0125], 0.012, metal),
          _box("camera_mount", [cx, cy, cz + 0.016], (0.10, 0.035, 0.008), 0.0, dark)]
    return s

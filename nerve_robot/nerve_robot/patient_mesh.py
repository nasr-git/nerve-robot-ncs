"""Realistic patient: a MakeHuman (CC0) skinned model posed with numpy.

The Collada export (rest pose, 'Game engine' skeleton) is posed by giving each
bone a rotation and applying linear-blend skinning:

    x' = sum_k w_k * ( p'_j + R_j S_j (x - q_j) )

q_j: rest joint position (rest body turned to face +y of the robot base frame),
p'_j: posed joint position (forward kinematics), R_j: bone rotation,
S_j: optional stretch along the bone (fits the forearm to the arm model).

Pose: seated on the chair, leaning towards the table; the LEFT forearm lies
supinated (palm up) exactly on the parametric ForearmModel the robot examines;
the right forearm rests on the table; feet flat on the floor.

Pure numpy (+ xml); no ROS, no Blender.
"""

import os
from typing import Dict

import numpy as np

from nerve_robot.dae_skin import load as load_dae
from nerve_robot.vision import ForearmModel

FLOOR_Z = -0.72
SEAT_TOP = FLOOR_Z + 0.46
HIP_BEHIND_EDGE = 0.215      # hip joints behind the table edge (belly ~1 cm from the edge)
MIDLINE_OFFSET = 0.15       # body midline this far to the right (+x) of the examined elbow
TABLE_LEG_INSET = 0.03      # table legs this far in from the corners (clear of the knees)
# MakeHuman (X left, Y up, Z forward) -> base frame with the patient facing +y:
#   forward -> +y, left -> -x, up -> +z
MH_TO_W = np.array([[-1.0, 0, 0], [0, 0, 1.0], [0, 1.0, 0]])
U, V, Z = np.array([0, 1.0, 0]), np.array([-1.0, 0, 0]), np.array([0, 0, 1.0])
FINGERS = ("index", "middle", "ring", "pinky", "thumb")


def _unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def rot_about(axis, angle):
    a = _unit(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def aim(d_rest, s_rest, d_target, s_target):
    """Rotation taking d_rest -> d_target and secondary s_rest -> s_target (both projected)."""
    def frame(d, s):
        d = _unit(d)
        s = np.asarray(s, float) - np.dot(s, d) * d
        if np.linalg.norm(s) < 1e-6:
            s = np.cross(d, Z) if abs(d[2]) < 0.9 else np.cross(d, [1.0, 0, 0])
        s = _unit(s)
        return np.column_stack([d, s, np.cross(d, s)])
    return frame(d_target, s_target) @ frame(d_rest, s_rest).T


def stretch(d, s):
    d = _unit(d)
    return np.eye(3) + (s - 1.0) * np.outer(d, d)


def two_bone(A, C, a, b, bend):
    d = C - A
    L = float(np.clip(np.linalg.norm(d), 1e-6, a + b - 1e-6))
    dn = _unit(d)
    x = (a * a - b * b + L * L) / (2 * L)
    h = np.sqrt(max(a * a - x * x, 0.0))
    return A + dn * x + _unit(bend - np.dot(bend, dn) * dn) * h


class PatientMesh:
    def __init__(self, dae_path: str):
        joints, meshes = load_dae(dae_path)
        self.src = os.path.abspath(dae_path)
        self.dir = os.path.dirname(self.src)
        self.names = list(joints)                                    # hierarchy order
        self.parent = {k: joints[k]["parent"] for k in joints}
        self.q = {k: MH_TO_W @ joints[k]["world"][:3, 3] for k in joints}
        self.meshes = []
        for m in meshes:
            v = (m["bind_shape"] @ np.c_[m["pos"], np.ones(len(m["pos"]))].T).T[:, :3]
            jidx = np.array([self.names.index(n) for n in m["joint_names"]])
            self.meshes.append({"name": m["name"].replace("patient-", "").replace("Object", ""), "geom_id": m["geom_id"],
                                "rest": v @ MH_TO_W.T, "tris": m["tris"], "corner_v": m["corner_v"],
                                "corner_uv": m["corner_uv"], "J": jidx[m["J"]], "W": m["W"],
                                "image": m["image"], "color": m["color"]})
        q = self.q
        self.len = {"upper": np.linalg.norm(q["lowerarm_l"] - q["upperarm_l"]),
                    "lower": np.linalg.norm(q["hand_l"] - q["lowerarm_l"]),
                    "thigh": np.linalg.norm(q["calf_l"] - q["thigh_l"]),
                    "shin": np.linalg.norm(q["foot_l"] - q["calf_l"])}

    def bone(self, a, b):
        return self.q[b] - self.q[a]

    def palm_normal(self, side):
        d = self.bone(f"hand_{side}", f"middle_01_{side}")
        a = self.q[f"index_01_{side}"] - self.q[f"pinky_01_{side}"]     # towards the thumb
        n = _unit(np.cross(d, a))
        # left hand: d x a points out of the palm when the body faces +y (checked in tests)
        return n if side == "l" else -n

    # ------------------------------------------------------------------ pose
    def fk(self, R, S, hip_c):
        q = self.q
        hip_rest = 0.5 * (q["thigh_l"] + q["thigh_r"])
        P = {}
        for k in self.names:
            p = self.parent[k]
            if p is None:
                P[k] = hip_c + (q[k] - hip_rest)
            else:
                P[k] = P[p] + R[p] @ S.get(p, np.eye(3)) @ (q[k] - q[p])
        return P

    def solve_pose(self, arm: ForearmModel, table_cfg: Dict) -> Dict:
        q = self.q
        R = {k: np.eye(3) for k in self.names}
        S: Dict[str, np.ndarray] = {}
        u_arm = np.array([np.cos(arm.yaw), np.sin(arm.yaw), 0.0])
        elbow_t = arm.arm_to_world(np.array(-0.015), np.array(0.0), np.array(0.033))
        wrist_t = arm.arm_to_world(np.array(arm.length - 0.012), np.array(0.0), np.array(0.021))

        edge_y = table_cfg["center"][1] - table_cfg["size"][1] / 2

        def set_lean(lean):
            for k, f in (("spine_01", 0.35), ("spine_02", 0.7), ("spine_03", 1.0),
                         ("clavicle_l", 1.0), ("clavicle_r", 1.0), ("neck_01", 0.55)):
                R[k] = rot_about(V, f * lean)
            R["head"] = rot_about(Z, np.radians(12)) @ rot_about(V, 0.35 * lean)

        # hips: on the seat, a fixed distance behind the table edge (the belly touches the
        # edge at most); the patient leans forward until the left shoulder reaches the elbow
        leg_x = table_cfg["center"][0] + table_cfg["size"][0] / 2 - TABLE_LEG_INSET
        mid_x = min(arm.elbow_xy[0] + MIDLINE_OFFSET, leg_x - 0.21)   # right knee clear of the table leg
        hip_c = np.array([mid_x, edge_y - HIP_BEHIND_EDGE, SEAT_TOP + 0.09])
        best = None
        for lean in np.radians(np.linspace(0.0, 40.0, 161)):
            set_lean(lean)
            P = self.fk(R, S, hip_c)
            d = np.linalg.norm(P["upperarm_l"] - elbow_t) - self.len["upper"]
            if best is None or abs(d) < abs(best[0]):
                best = (d, lean)
        set_lean(best[1])
        P = self.fk(R, S, hip_c)

        # ---- left (examined) arm
        d_up, d_lo = self.bone("upperarm_l", "lowerarm_l"), self.bone("lowerarm_l", "hand_l")
        d_hd = self.bone("hand_l", "middle_01_l")
        palm = self.palm_normal("l")
        t_up, t_lo = elbow_t - P["upperarm_l"], wrist_t - elbow_t
        R["upperarm_l"] = aim(d_up, np.cross(d_up, d_lo), t_up, np.cross(t_up, t_lo))
        S["upperarm_l"] = stretch(d_up, np.linalg.norm(t_up) / self.len["upper"])
        R["lowerarm_l"] = aim(d_lo, palm, t_lo, Z)
        S["lowerarm_l"] = stretch(d_lo, np.linalg.norm(t_lo) / self.len["lower"])
        R["hand_l"] = aim(d_hd, palm, _unit(u_arm - 0.05 * Z), Z)
        for k in self.names:
            if k.endswith("_l") and k.startswith(FINGERS):
                R[k] = R["hand_l"]

        # ---- right arm: forearm resting on the table near the edge, palm down
        P = self.fk(R, S, hip_c)
        sh = P["upperarm_r"]
        dz = sh[2] - 0.035
        horiz = np.sqrt(max(self.len["upper"] ** 2 - dz ** 2, 0.0))
        elbow_r = np.array([sh[0] + 0.03, max(sh[1] + horiz, edge_y + 0.035), 0.035])
        fdir = _unit(np.array([-0.5, 1.0, 0.0]))                  # forward and towards the midline
        wrist_r = elbow_r + self.len["lower"] * fdir + np.array([0, 0, -0.012])
        d_up, d_lo = self.bone("upperarm_r", "lowerarm_r"), self.bone("lowerarm_r", "hand_r")
        d_hd = self.bone("hand_r", "middle_01_r")
        palm_r = self.palm_normal("r")
        t_up, t_lo = elbow_r - sh, wrist_r - elbow_r
        R["upperarm_r"] = aim(d_up, np.cross(d_up, d_lo), t_up, np.cross(t_up, t_lo))
        S["upperarm_r"] = stretch(d_up, np.linalg.norm(t_up) / self.len["upper"])
        R["lowerarm_r"] = aim(d_lo, palm_r, t_lo, -Z)
        R["hand_r"] = aim(d_hd, palm_r, _unit(fdir - 0.05 * Z), -Z)
        for k in self.names:
            if k.endswith("_r") and k.startswith(FINGERS):
                R[k] = R["hand_r"]

        # ---- legs: thighs forward, shins down, feet flat on the floor
        P = self.fk(R, S, hip_c)
        for side in ("l", "r"):
            H = P[f"thigh_{side}"]
            ankle = np.array([H[0], H[1] + self.len["thigh"] + 0.05, FLOOR_Z + q[f"foot_{side}"][2]])
            K = two_bone(H, ankle, self.len["thigh"], self.len["shin"], bend=U + 0.4 * Z)
            R[f"thigh_{side}"] = aim(self.bone(f"thigh_{side}", f"calf_{side}"), V, K - H, V)
            R[f"calf_{side}"] = aim(self.bone(f"calf_{side}", f"foot_{side}"), V, ankle - K, V)
        P = self.fk(R, S, hip_c)
        return {"R": R, "S": S, "P": P, "hip_c": hip_c, "elbow_target": elbow_t,
                "wrist_target": wrist_t, "shoulder_gap": float(best[0]), "lean_deg": float(np.degrees(best[1])),
                "elbow_r": elbow_r, "wrist_r": wrist_r}

    # ------------------------------------------------------------------ skin
    def skin(self, pose: Dict):
        """Posed vertex positions (world) for every mesh."""
        R, S, P = pose["R"], pose["S"], pose["P"]
        q = self.q
        Ms = np.stack([R[k] @ S.get(k, np.eye(3)) for k in self.names])   # (nj,3,3)
        qj = np.stack([q[k] for k in self.names])
        pj = np.stack([P[k] for k in self.names])
        out = []
        for m in self.meshes:
            x = m["rest"]
            acc = np.zeros_like(x)
            for c in range(m["J"].shape[1]):
                j, w = m["J"][:, c], m["W"][:, c]
                rel = x - qj[j]
                acc += w[:, None] * (pj[j] + np.einsum("nij,nj->ni", Ms[j], rel))
            out.append(acc)
        return out


# ---------------------------------------------------------------------- colours
SKIN_TONE = (0.80, 0.60, 0.48)


def _load_image(path):
    try:
        import cv2
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is None:
            return None
        if img.ndim == 2:
            img = np.dstack([img] * 3)
        rgb = img[..., [2, 1, 0]].astype(float) / 255.0
        alpha = img[..., 3].astype(float) / 255.0 if img.shape[2] == 4 else np.ones(img.shape[:2])
        return rgb, alpha
    except ImportError:
        import matplotlib.image as mpimg
        img = mpimg.imread(path)
        rgb = img[..., :3].astype(float)
        alpha = img[..., 3].astype(float) if img.shape[2] == 4 else np.ones(img.shape[:2])
        return rgb, alpha


def corner_colors(pm: "PatientMesh", m: Dict):
    """RGB per triangle corner (texture sampled at the UVs) and a keep-mask per triangle
    (drops the transparent parts of the hair cards)."""
    nt = len(m["tris"])
    if m["image"] is None or m["corner_uv"] is None:
        col = np.array(SKIN_TONE if m["name"] == "base" else (m["color"] if m["color"] is not None else (0.7, 0.7, 0.7)))
        return np.tile(col, (nt, 3, 1)), np.ones(nt, bool)
    loaded = _load_image(os.path.join(pm.dir, m["image"]))
    if loaded is None:
        return np.tile([0.6, 0.6, 0.6], (nt, 3, 1)), np.ones(nt, bool)
    rgb, alpha = loaded
    h, w = alpha.shape
    uv = m["corner_uv"][m["tris"]]                       # (nt,3,2)
    px = np.clip((uv[..., 0] % 1.0) * (w - 1), 0, w - 1).astype(int)
    py = np.clip((1.0 - (uv[..., 1] % 1.0)) * (h - 1), 0, h - 1).astype(int)
    cols = rgb[py, px]
    # average a few texels around the triangle centre for flat-looking cloth
    c_uv = uv.mean(1)
    cx = np.clip((c_uv[:, 0] % 1.0) * (w - 1), 0, w - 1).astype(int)
    cy = np.clip((1.0 - (c_uv[:, 1] % 1.0)) * (h - 1), 0, h - 1).astype(int)
    keep = alpha[cy, cx] > 0.45 if "short" in m["name"] or "hair" in m["name"] else np.ones(nt, bool)
    return cols, keep


def triangles(pm: "PatientMesh", posed):
    """(n,3,3) world triangles and (n,3,3) corner colours for the whole patient."""
    T, C = [], []
    for m, x in zip(pm.meshes, posed):
        cols, keep = corner_colors(pm, m)
        tri = x[m["corner_v"][m["tris"]]]
        T.append(tri[keep])
        C.append(cols[keep])
    return np.concatenate(T), np.concatenate(C)


# ------------------------------------------------------------ fit to the arm model
def _ray_top(tris, xy):
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    v0, v1 = b[:, :2] - a[:, :2], c[:, :2] - a[:, :2]
    v2 = np.asarray(xy, float) - a[:, :2]
    den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
    ok = np.abs(den) > 1e-12
    dd = np.where(ok, den, 1.0)
    u = np.where(ok, (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / dd, -1)
    w = np.where(ok, (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / dd, -1)
    hit = ok & (u >= 0) & (w >= 0) & (u + w <= 1)
    if not hit.any():
        return None
    return float((a[hit, 2] + u[hit] * (b[hit, 2] - a[hit, 2]) + w[hit] * (c[hit, 2] - a[hit, 2])).max())


def fit_to_arm(pm: "PatientMesh", posed, arm: ForearmModel):
    """Squash the examined forearm and hand vertically, slice by slice along the arm,
    so the top of the skin follows the ForearmModel the robot touches (the 3D arm is
    a little more muscular than the model). Returns new vertex arrays."""
    base = pm.meshes[0]
    x = posed[0]
    tris = x[base["corner_v"][base["tris"]]]
    L = arm.length
    xs = np.linspace(-0.05, L + arm.palm_len, 40)
    tz = arm.table_z
    f = np.ones_like(xs)
    for i, xa in enumerate(xs):
        w = arm.arm_to_world(np.array(xa), np.array(0.0), np.array(0.0))
        near = np.linalg.norm(tris.mean(1)[:, :2] - w[:2], axis=1) < 0.05
        top = _ray_top(tris[near], w[:2]) if near.any() else None
        hm = float(arm.surface_height(np.array(xa), np.array(0.0)))
        if top is not None and top - tz > 0.01 and hm > 0.005:
            f[i] = np.clip(hm / (top - tz), 0.55, 1.15)
    f = np.convolve(np.pad(f, 2, mode="edge"), np.ones(5) / 5, "valid")
    out = []
    for m, v in zip(pm.meshes, posed):
        xa, ya = arm.world_to_arm(v[:, 0], v[:, 1])
        fac = np.interp(xa, xs, f, left=f[0], right=f[-1])
        # full effect on the forearm/hand, fading out over the elbow into the upper arm
        along = np.clip((xa + 0.09) / 0.05, 0, 1)
        across = np.clip((0.10 - np.abs(ya)) / 0.02, 0, 1)
        low = np.clip((0.14 - (v[:, 2] - tz)) / 0.03, 0, 1)
        above_table = np.clip((v[:, 2] - tz + 0.01) / 0.01, 0, 1)   # never touch the legs/feet below
        b = along * across * low * above_table
        z = tz + (v[:, 2] - tz) * (1 + b * (fac - 1))
        out.append(np.column_stack([v[:, 0], v[:, 1], z]))
    return out


# ---------------------------------------------------------------- posed Collada
def vertex_normals(x, tris_v):
    n = np.zeros_like(x)
    fn = np.cross(x[tris_v[:, 1]] - x[tris_v[:, 0]], x[tris_v[:, 2]] - x[tris_v[:, 0]])
    for k in range(3):
        np.add.at(n, tris_v[:, k], fn)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)


def write_posed_dae(pm: "PatientMesh", posed, out_dir: str, name: str = "patient_posed.dae") -> str:
    """Write the posed patient as a static Collada file (Z up, base-frame coordinates)
    next to a copy of its textures. RViz shows it with a MESH_RESOURCE marker."""
    import shutil
    import xml.etree.ElementTree as ET
    ns = "http://www.collada.org/2005/11/COLLADASchema"
    N = "{" + ns + "}"
    ET.register_namespace("", ns)
    tree = ET.parse(pm.src)
    root = tree.getroot()
    ids = {e.get("id"): e for e in root.iter() if e.get("id")}
    for m, x in zip(pm.meshes, posed):
        mesh = ids[m["geom_id"]].find(N + "mesh")
        vin = mesh.find(N + "vertices").find(N + "input")
        psrc = ids[vin.get("source")[1:]]
        fa = psrc.find(N + "float_array")
        fa.text = " ".join(f"{v:.5f}" for v in x.ravel())
        fa.set("count", str(x.size))
        psrc.find(N + "technique_common").find(N + "accessor").set("count", str(len(x)))
        poly = mesh.find(N + "polylist")
        inputs = {i.get("semantic"): i for i in poly.findall(N + "input")}
        stride = max(int(i.get("offset")) for i in inputs.values()) + 1
        p = np.array(poly.find(N + "p").text.split(), int).reshape(-1, stride)
        vc = np.array(poly.find(N + "vcount").text.split(), int)
        vo = int(inputs["VERTEX"].get("offset"))
        # smooth per-vertex normals; the NORMAL index becomes the vertex index
        tv = m["corner_v"][m["tris"]]
        nrm = vertex_normals(x, tv)
        nsrc = ids[inputs["NORMAL"].get("source")[1:]]
        nfa = nsrc.find(N + "float_array")
        nfa.text = " ".join(f"{v:.4f}" for v in nrm.ravel())
        nfa.set("count", str(nrm.size))
        nsrc.find(N + "technique_common").find(N + "accessor").set("count", str(len(nrm)))
        p[:, int(inputs["NORMAL"].get("offset"))] = p[:, vo]
        # hair cards: drop the transparent polygons (RViz does not sort transparency well)
        if m["image"] and ("short" in m["name"] or "hair" in m["name"]):
            loaded = _load_image(os.path.join(pm.dir, m["image"]))
            if loaded is not None:
                _, alpha = loaded
                h, w = alpha.shape
                starts = np.concatenate([[0], np.cumsum(vc)[:-1]])
                uvs = m["corner_uv"]
                keep = []
                for st, c in zip(starts, vc):
                    uv = uvs[st:st + c].mean(0)
                    keep.append(alpha[int(np.clip((1 - uv[1] % 1) * (h - 1), 0, h - 1)),
                                      int(np.clip((uv[0] % 1) * (w - 1), 0, w - 1))] > 0.45)
                keep = np.array(keep)
                rows = np.concatenate([np.arange(st, st + c) for st, c, k in zip(starts, vc, keep) if k])
                p, vc = p[rows], vc[keep]
                poly.set("count", str(len(vc)))
        poly.find(N + "vcount").text = " ".join(map(str, vc))
        poly.find(N + "p").text = " ".join(map(str, p.ravel()))
    # skin colour, matte materials
    for eff in root.iter(N + "effect"):
        for spec in eff.iter(N + "specular"):
            c = spec.find(N + "color")
            if c is not None:
                c.text = "0.05 0.05 0.05 1"
        if eff.get("id", "").startswith("DefaultSkin"):
            for d in eff.iter(N + "diffuse"):
                c = d.find(N + "color")
                if c is not None:
                    c.text = " ".join(str(v) for v in SKIN_TONE) + " 1"
    # static scene: no skeleton, no controllers, identity node transforms
    lib = root.find(N + "library_controllers")
    if lib is not None:
        root.remove(lib)
    for vs in root.find(N + "library_visual_scenes"):
        for node in list(vs.findall(N + "node")):
            ic = node.find(N + "instance_controller")
            if ic is None:
                vs.remove(node)
                continue
            mtx = node.find(N + "matrix")
            if mtx is not None:
                mtx.text = "1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1"
            ctrl_src = ic.get("url")[1:]
            gid = next(m["geom_id"] for m in pm.meshes if ctrl_src.startswith("patient-" + m["name"]))
            ig = ET.SubElement(node, N + "instance_geometry", {"url": "#" + gid})
            for bm in ic.findall(N + "bind_material"):
                ig.append(bm)
            for sk in ic.findall(N + "skeleton"):
                pass
            node.remove(ic)
    asset = root.find(N + "asset")
    up = asset.find(N + "up_axis")
    if up is None:
        up = ET.SubElement(asset, N + "up_axis")
    up.text = "Z_UP"
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, name)
    tree.write(out, xml_declaration=True, encoding="utf-8")
    src_tex = os.path.join(pm.dir, "textures")
    if os.path.isdir(src_tex):
        shutil.copytree(src_tex, os.path.join(out_dir, "textures"), dirs_exist_ok=True)
    return out


def body_collision_from_pose(pose: Dict):
    """Conservative MoveIt shapes for the posed patient (not the examined forearm):
    trunk, head and the left upper arm starting 10 cm behind the elbow."""
    P = pose["P"]
    trunk_lo, trunk_hi = P["pelvis"], P["spine_03"] + 0.6 * (P["neck_01"] - P["spine_03"])
    head = P["head"] + np.array([0.0, 0.02, 0.09])
    sh, el = P["upperarm_l"], P["lowerarm_l"]
    start = el + 0.10 * _unit(sh - el)
    return [
        {"type": "cylinder", "name": "patient_trunk", "start": trunk_lo.tolist(), "end": trunk_hi.tolist(),
         "radius": 0.17, "color": (0.6, 0.6, 0.6)},
        {"type": "ellipsoid", "name": "patient_head", "center": head.tolist(), "size": [0.24, 0.24, 0.28],
         "yaw": 0.0, "color": (0.6, 0.6, 0.6)},
        {"type": "cylinder", "name": "patient_upper_arm", "start": start.tolist(), "end": sh.tolist(),
         "radius": 0.04, "color": (0.6, 0.6, 0.6)},
    ]

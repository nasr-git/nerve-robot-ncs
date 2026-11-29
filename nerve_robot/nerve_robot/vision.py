"""RGB-D anatomical landmark localisation for median motor NCS.

Two parts:

``ForearmModel`` + ``render_rgbd``
    A parametric forearm/hand (supinated, resting on the table) and a pinhole
    RGB-D camera looking down at it. Used in simulation to generate
    patient-specific images *with ground truth*, so the detector's
    localisation error can be measured. Replace with a real RGB-D stream
    (e.g. RealSense ``/camera/color`` + ``/camera/aligned_depth_to_color``)
    on hardware.

``detect_landmarks``
    OpenCV pipeline: skin segmentation -> largest contour -> principal axis
    (PCA) -> width profile -> wrist crease (narrowest section) -> anthropometric
    placement of the three sites -> back-projection to 3-D with the depth image
    -> surface normal from the depth gradient.

Sites (standard median motor study):
    ``apb``   active recording electrode over abductor pollicis brevis belly
    ``wrist`` distal stimulation, 8 cm proximal to the active electrode
    ``elbow`` proximal stimulation, antecubital fossa medial to biceps tendon
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

SITES = ("apb", "wrist", "elbow")


# --------------------------------------------------------------------------
# camera
# --------------------------------------------------------------------------

@dataclass
class Camera:
    width: int = 640
    height: int = 480
    fx: float = 525.0
    fy: float = 525.0
    cx: float = 319.5
    cy: float = 239.5
    # camera centre in robot base frame; optical axis looks straight down
    position: Tuple[float, float, float] = (0.45, 0.0, 0.85)

    # world -> camera:  x_c = x_w - px,  y_c = -(y_w - py),  z_c = pz - z_w
    def world_to_cam(self, p: np.ndarray) -> np.ndarray:
        px, py, pz = self.position
        p = np.atleast_2d(p)
        return np.stack([p[:, 0] - px, -(p[:, 1] - py), pz - p[:, 2]], 1)

    def cam_to_world(self, c: np.ndarray) -> np.ndarray:
        px, py, pz = self.position
        c = np.atleast_2d(c)
        return np.stack([c[:, 0] + px, -c[:, 1] + py, pz - c[:, 2]], 1)

    def project(self, p_world: np.ndarray) -> np.ndarray:
        c = self.world_to_cam(p_world)
        return np.stack([self.fx * c[:, 0] / c[:, 2] + self.cx,
                         self.fy * c[:, 1] / c[:, 2] + self.cy], 1)

    def backproject(self, u: float, v: float, depth: float) -> np.ndarray:
        c = np.array([[(u - self.cx) * depth / self.fx, (v - self.cy) * depth / self.fy, depth]])
        return self.cam_to_world(c)[0]


# --------------------------------------------------------------------------
# parametric forearm
# --------------------------------------------------------------------------

@dataclass
class ForearmModel:
    """Supinated right forearm. Arm frame: origin at elbow crease centre,
    +x towards the hand, +y radial (thumb side), +z up."""
    elbow_xy: Tuple[float, float] = (0.45, -0.17)   # in robot base frame
    yaw: float = np.pi / 2                          # arm +x along base +y
    length: float = 0.25                            # elbow crease -> wrist crease
    w_elbow: float = 0.078
    w_wrist: float = 0.056
    t_elbow: float = 0.060                          # thickness
    t_wrist: float = 0.038
    palm_len: float = 0.10
    palm_w: float = 0.082
    table_z: float = 0.0

    # --- geometry in arm frame -----------------------------------------
    def half_width(self, x: np.ndarray) -> np.ndarray:
        L = self.length
        fx = np.clip(x / L, 0, 1)
        w_fore = self.w_elbow + (self.w_wrist - self.w_elbow) * fx ** 0.8
        # palm widens quickly after the wrist crease
        xp = np.clip((x - L) / 0.03, 0, 1)
        w = np.where(x <= L, w_fore, self.w_wrist + (self.palm_w - self.w_wrist) * xp)
        w = np.where((x < -0.04) | (x > L + self.palm_len), 0.0, w)
        return w / 2.0

    def thickness(self, x: np.ndarray) -> np.ndarray:
        L = self.length
        fx = np.clip(x / L, 0, 1)
        t = self.t_elbow + (self.t_wrist - self.t_elbow) * fx
        return np.where(x > L, self.t_wrist * 0.8, t)

    def surface_height(self, xa: np.ndarray, ya: np.ndarray) -> np.ndarray:
        """Height of the skin above the table (0 where no arm)."""
        hw = self.half_width(xa)
        r = np.where(hw > 0, ya / np.maximum(hw, 1e-6), 2.0)
        h = self.thickness(xa) * np.sqrt(np.clip(1 - r ** 2, 0, 1))
        # thenar eminence bulge (radial palm) and thumb
        L = self.length
        thenar = 0.012 * np.exp(-(((xa - L - 0.035) / 0.022) ** 2 + ((ya - 0.022) / 0.015) ** 2))
        thumb = ((xa > L + 0.02) & (xa < L + 0.09) &
                 (np.abs(ya - (hw + 0.002 + 0.25 * (xa - L - 0.02))) < 0.011))
        h = np.where(hw > 0, h + thenar, 0.0)
        h = np.where(thumb, np.maximum(h, 0.018), h)
        return h

    def arm_to_world(self, xa, ya, za=None) -> np.ndarray:
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        ex, ey = self.elbow_xy
        xw = ex + c * xa - s * ya
        yw = ey + s * xa + c * ya
        zw = self.table_z + (za if za is not None else self.surface_height(xa, ya))
        return np.stack([xw, yw, zw], -1)

    def world_to_arm(self, xw, yw) -> Tuple[np.ndarray, np.ndarray]:
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        dx, dy = xw - self.elbow_xy[0], yw - self.elbow_xy[1]
        return c * dx + s * dy, -s * dx + c * dy

    def true_landmarks(self) -> Dict[str, np.ndarray]:
        L = self.length
        apb = (L + 0.035, 0.022)
        # 8 cm proximal to the active electrode, between FCR and PL tendons
        wrist = (apb[0] - 0.080, 0.004)
        elbow = (0.015, -0.010)
        out = {}
        for k, (xa, ya) in {"apb": apb, "wrist": wrist, "elbow": elbow}.items():
            out[k] = self.arm_to_world(np.array(xa), np.array(ya))
        return out


def random_forearm(rng: np.random.Generator) -> ForearmModel:
    s = rng.uniform(0.9, 1.1)
    return ForearmModel(
        elbow_xy=(0.45 + rng.normal(0, 0.02), -0.17 + rng.normal(0, 0.02)),
        yaw=np.pi / 2 + np.deg2rad(rng.normal(0, 8)),
        length=0.25 * s, w_elbow=0.078 * s, w_wrist=0.056 * s,
        t_elbow=0.060 * s, t_wrist=0.038 * s, palm_len=0.10 * s, palm_w=0.082 * s,
    )


def render_rgbd(arm: ForearmModel, cam: Optional[Camera] = None,
                rng: Optional[np.random.Generator] = None,
                depth_noise_m: float = 0.0015) -> Tuple[np.ndarray, np.ndarray]:
    """Ray-cast the forearm into a BGR image (uint8) and depth image (m, float32)."""
    cam = cam or Camera()
    rng = rng or np.random.default_rng()
    u, v = np.meshgrid(np.arange(cam.width), np.arange(cam.height))
    dx = (u - cam.cx) / cam.fx
    dy = (v - cam.cy) / cam.fy
    px, py, pz = cam.position
    # march each ray downward from above the tallest point of the arm
    z = np.full(u.shape, arm.table_z, float)
    hit = np.zeros(u.shape, bool)
    for zr in np.arange(arm.table_z + 0.09, arm.table_z, -0.0015):
        d = pz - zr
        xa, ya = arm.world_to_arm(px + dx * d, py - dy * d)
        h = arm.table_z + arm.surface_height(xa, ya)
        new = (~hit) & (h >= zr)
        z[new] = h[new]
        hit |= new
    depth = (pz - z).astype(np.float32)
    on_arm = z > arm.table_z + 1e-4

    img = np.empty((cam.height, cam.width, 3), np.float32)
    img[:] = (120, 105, 95)                  # BGR grey-blue table / drape
    # Lambert shading from the height gradient
    gy, gx = np.gradient(z * 1000.0)
    shade = np.clip(1.0 - 0.35 * np.hypot(gx, gy), 0.55, 1.0)
    skin = np.array([135, 165, 215], np.float32)
    img[on_arm] = skin * shade[on_arm, None]
    img += rng.normal(0, 4.0, img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    depth = depth + rng.normal(0, depth_noise_m, depth.shape).astype(np.float32)
    return img, depth


# --------------------------------------------------------------------------
# detection
# --------------------------------------------------------------------------

@dataclass
class LandmarkResult:
    points: Dict[str, np.ndarray] = field(default_factory=dict)   # base frame, m
    normals: Dict[str, np.ndarray] = field(default_factory=dict)
    pixels: Dict[str, Tuple[int, int]] = field(default_factory=dict)
    axis_px: Optional[Tuple[np.ndarray, np.ndarray]] = None
    debug: Optional[np.ndarray] = None
    ok: bool = False
    message: str = ""


def segment_skin(bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(hsv, (0, 40, 60), (25, 200, 255))
    ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    m2 = cv2.inRange(ycc, (0, 135, 85), (255, 180, 135))
    m = cv2.bitwise_and(m1, m2)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    return m


def _normal_at(depth: np.ndarray, cam: Camera, u: int, v: int, r: int = 6) -> np.ndarray:
    pts = []
    for dv in range(-r, r + 1, 2):
        for du in range(-r, r + 1, 2):
            uu, vv = u + du, v + dv
            if 0 <= uu < depth.shape[1] and 0 <= vv < depth.shape[0]:
                pts.append(cam.backproject(uu, vv, float(depth[vv, uu])))
    P = np.array(pts)
    P = P - P.mean(0)
    n = np.linalg.svd(P)[2][-1]
    return n if n[2] > 0 else -n


# Along-axis bias correction (m, towards the hand), estimated once on a separate
# calibration set of simulated arms (calibrate_bias(), seeds 1000-1039). The
# silhouette-based crease detector places the wrist crease slightly proximal.
ALONG_BIAS = {"apb": 0.0047, "wrist": 0.0045, "elbow": 0.0022}


def detect_landmarks(bgr: np.ndarray, depth: np.ndarray, cam: Optional[Camera] = None,
                     elbow_prior_xy: Tuple[float, float] = (0.45, -0.17),
                     radial_sign_hint: Optional[int] = None,
                     draw: bool = True,
                     along_bias: Optional[Dict[str, float]] = None) -> LandmarkResult:
    cam = cam or Camera()
    bias = ALONG_BIAS if along_bias is None else along_bias
    res = LandmarkResult()
    mask = segment_skin(bgr)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        res.message = "no skin region found"
        return res
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < 3000:
        res.message = "skin region too small"
        return res
    blob = np.zeros_like(mask)
    cv2.drawContours(blob, [c], -1, 255, -1)
    vs, us = np.nonzero(blob)
    P = np.stack([us, vs], 1).astype(float)
    mean = P.mean(0)
    _, _, Vt = np.linalg.svd(P - mean, full_matrices=False)
    ax = Vt[0]
    # orient axis elbow -> hand using the elbow prior (arm rests on an armrest)
    prior_px = cam.project(np.array([[*elbow_prior_xy, 0.0]]))[0]
    if np.dot(prior_px - mean, ax) > 0:
        ax = -ax
    perp = np.array([-ax[1], ax[0]])
    s = (P - mean) @ ax
    t = (P - mean) @ perp
    s0, s1 = s.min(), s.max()
    nb = int(s1 - s0) + 1
    bins = np.clip((s - s0).astype(int), 0, nb - 1)
    lo = np.full(nb, np.inf)
    hi = np.full(nb, -np.inf)
    np.minimum.at(lo, bins, t)
    np.maximum.at(hi, bins, t)
    width = np.where(np.isfinite(lo), hi - lo, 0)
    width = np.convolve(width, np.ones(9) / 9, "same")
    centre = np.where(np.isfinite(lo), (hi + lo) / 2, 0)

    # wrist crease = distal-most point of the narrow section (55-85 % of the
    # length) just before the palm widens; the distal forearm is almost
    # parallel-sided, so a plain argmin would drift proximally
    a, b = int(0.55 * nb), int(0.88 * nb)
    w_min = float(np.min(width[a:b]))
    narrow = np.flatnonzero(width[a:b] <= w_min + 1.5)
    i_w = a + int(narrow[-1])
    # pixel scale (m/px) from the depth at the wrist
    pw = mean + ax * (s0 + i_w) + perp * centre[i_w]
    d_w = float(np.median(depth[int(pw[1]) - 3:int(pw[1]) + 4, int(pw[0]) - 3:int(pw[0]) + 4]))
    m_per_px = d_w / cam.fx

    # radial side = side of the thumb: more hand pixels on that side
    if radial_sign_hint is None:
        hand = s - s0 > i_w + 0.02 / m_per_px
        # reference = forearm centreline at the wrist (the hand centre is
        # itself pulled towards the thumb)
        side = np.sign(np.sum(t[hand] - centre[i_w]))
        radial = int(side) if side != 0 else 1
    else:
        radial = radial_sign_hint

    def px_at(dist_from_wrist_m: float, lateral_m: float) -> np.ndarray:
        i = int(np.clip(i_w + dist_from_wrist_m / m_per_px, 0, nb - 1))
        c_i = centre[min(i, i_w)]          # distal to the crease use the wrist centreline
        return mean + ax * (s0 + i) + perp * (c_i + radial * lateral_m / m_per_px)

    # elbow crease = proximal end + 4 cm (contour starts ~4 cm above the crease)
    elbow_from_wrist = (0 - i_w) * m_per_px + 0.04 + 0.015
    targets = {
        "apb": px_at(0.035 + bias.get("apb", 0.0), 0.022),
        "wrist": px_at(0.035 - 0.080 + bias.get("wrist", 0.0), 0.004),
        "elbow": px_at(elbow_from_wrist + bias.get("elbow", 0.0), -0.010),
    }
    for k, (u, v) in targets.items():
        ui, vi = int(round(u)), int(round(v))
        if not (0 <= ui < depth.shape[1] and 0 <= vi < depth.shape[0]):
            res.message = f"{k} outside image"
            return res
        d = float(np.median(depth[vi - 2:vi + 3, ui - 2:ui + 3]))
        res.points[k] = cam.backproject(u, v, d)
        res.normals[k] = _normal_at(depth, cam, ui, vi)
        res.pixels[k] = (ui, vi)
    res.axis_px = (mean + ax * s0, mean + ax * s1)
    res.ok = True
    res.message = "ok"

    if draw:
        dbg = bgr.copy()
        cv2.drawContours(dbg, [c], -1, (0, 255, 0), 1)
        p0, p1 = res.axis_px
        cv2.line(dbg, tuple(int(x) for x in p0), tuple(int(x) for x in p1), (255, 255, 0), 1)
        cv2.circle(dbg, tuple(int(x) for x in pw), 4, (255, 0, 255), -1)
        colors = {"apb": (0, 0, 255), "wrist": (0, 200, 255), "elbow": (255, 0, 0)}
        for k, (ui, vi) in res.pixels.items():
            cv2.circle(dbg, (ui, vi), 6, colors[k], 2)
            cv2.putText(dbg, k, (ui + 8, vi - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colors[k], 1)
        res.debug = dbg
    return res


def localisation_errors(det: LandmarkResult, arm: ForearmModel) -> Dict[str, float]:
    gt = arm.true_landmarks()
    return {k: float(np.linalg.norm(det.points[k] - gt[k]) * 1000.0) for k in det.points}


def calibrate_bias(n: int = 40, seed0: int = 1000) -> Dict[str, float]:
    """Mean along-axis error of the uncorrected detector on n simulated arms."""
    errs = {k: [] for k in SITES}
    for i in range(n):
        rng = np.random.default_rng(seed0 + i)
        arm = random_forearm(rng)
        img, dep = render_rgbd(arm, rng=rng)
        det = detect_landmarks(img, dep, draw=False, along_bias={})
        if not det.ok:
            continue
        gt = arm.true_landmarks()
        for k in SITES:
            xa, _ = arm.world_to_arm(det.points[k][0], det.points[k][1])
            gx, _ = arm.world_to_arm(gt[k][0], gt[k][1])
            errs[k].append(float(gx - xa))
    return {k: float(np.mean(v)) for k, v in errs.items() if v}


# --------------------------------------------------------------------------
# helpers shared by the ROS nodes (single source of truth for the patient arm)
# --------------------------------------------------------------------------

def arm_from_seed(seed: int) -> ForearmModel:
    """seed 0 = nominal adult arm; any other seed = a random individual arm."""
    if int(seed) == 0:
        return ForearmModel()
    return random_forearm(np.random.default_rng(int(seed)))


def skin_height_world(arm: ForearmModel, x: float, y: float) -> float:
    """Height of the top surface (skin, else table) at base-frame (x, y)."""
    xa, ya = arm.world_to_arm(np.array(x), np.array(y))
    return float(arm.table_z + arm.surface_height(xa, ya))


def yaw_quaternion(yaw: float) -> Tuple[float, float, float, float]:
    return (0.0, 0.0, float(np.sin(yaw / 2)), float(np.cos(yaw / 2)))


def collision_primitives(arm: ForearmModel, n_segments: int = 6):
    """Conservative collision shapes for MoveIt, kept slightly inside the skin
    so the probe can still touch the surface.

    Returns a list of dicts:
      {"type": "cylinder", "start": xyz, "end": xyz, "radius": r}
      {"type": "box", "center": xyz, "size": (lx, ly, lz), "yaw": yaw}
    """
    prims = []
    L = arm.length
    xs = np.linspace(-0.04, L, n_segments + 1)
    for a, b in zip(xs[:-1], xs[1:]):
        hw = float(min(arm.half_width(np.array(a)), arm.half_width(np.array(b))))
        t = float(min(arm.thickness(np.array(a)), arm.thickness(np.array(b))))
        if hw <= 0:
            continue
        r = 0.8 * hw
        zc = 0.9 * t - r
        p0 = arm.arm_to_world(np.array(a), np.array(0.0), np.array(zc))
        p1 = arm.arm_to_world(np.array(b), np.array(0.0), np.array(zc))
        prims.append({"type": "cylinder", "start": p0.tolist(), "end": p1.tolist(), "radius": r})
    h_hand = float(arm.thickness(np.array(L + 0.05)))
    lz = 0.7 * h_hand
    c = arm.arm_to_world(np.array(L + 0.01 + (arm.palm_len - 0.01) / 2), np.array(0.0), np.array(lz / 2))
    prims.append({"type": "box", "center": c.tolist(),
                  "size": (float(arm.palm_len - 0.01), float(0.7 * arm.palm_w), float(lz)),
                  "yaw": float(arm.yaw)})
    return prims

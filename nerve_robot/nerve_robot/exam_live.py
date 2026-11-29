"""Live examination display, without ROS (tested in test/test_exam_live.py).

Turns the exam topics into shapes for RViz:
  * a status line above the patient (what the robot is doing now),
  * a pulsing ring on the site being examined (yellow moving, orange waiting
    for approval, green in contact), a flash at each stimulation,
  * a small green ring on each site already recorded,
  * the recorded CMAPs drawn live on the NCS machine's screen
    (S1 wrist on the upper channel, S2 elbow on the lower one).

Shapes use the format of patient_model (colour may have a 4th value, alpha).
`slots()` returns every slot name, so the node can delete unused markers.
"""

import json
import re
from typing import Dict, List, Optional

import numpy as np

def rviz_text(text: str) -> str:
    """RViz 2 draws every space in a text marker extremely wide, so labels are
    written without spaces: 'Wrist (stim S1)' -> 'Wrist(stimS1)', '18 mA' -> '18mA',
    'Moving to wrist' -> 'Moving_to_wrist'."""
    t = re.sub(r"\s+", " ", text.strip())
    t = re.sub(r"(\d) (mm|mA|N|ms|mV|cm|deg|s)\b", r"\1\2", t)
    t = t.replace(" (", "(").replace("( ", "(").replace(" )", ")").replace(": ", ":").replace(", ", ",")
    t = re.sub(r"\((\w+) (\w+)\)", r"(\1-\2)", t)
    return t.replace(" / ", "/").replace(" ", "_")


CHANNELS = ("wrist", "elbow")
CHANNEL_COLORS = {"wrist": (1.0, 0.85, 0.25, 1.0), "elbow": (0.35, 0.85, 1.0, 1.0)}
STATE_COLORS = {
    "moving": (1.0, 0.85, 0.1, 0.8),
    "awaiting_approval": (1.0, 0.5, 0.0, 0.85),
    "contact": (0.1, 0.85, 0.3, 0.85),
}
SITE_ORDER = ("apb", "wrist", "elbow")
SHORT = {"apb": "APB (recording)", "wrist": "wrist (S1)", "elbow": "elbow (S2)"}


class LiveState:
    def __init__(self, monitor: Dict, status_position: List[float]):
        self.monitor = monitor
        self.status_position = list(status_position)
        self.sites: Dict[str, List[float]] = {}
        self.state, self.site, self.message = "idle", None, "ready"
        self.contact: Dict[str, tuple] = {}          # site -> (force N, time)
        self.stim: Optional[tuple] = None             # (site, time, intensity mA)
        self.traces: Dict[str, Dict] = {}
        self.done = set()

    # ------------------------------------------------------------ inputs
    def on_sites(self, text: str):
        d = json.loads(text)
        self.sites = {k: list(v["position"]) for k, v in d.get("sites", {}).items()}

    def on_state(self, text: str, t: float):
        d = json.loads(text)
        new_state = d.get("state", "idle")
        if new_state == "running" and self.state in ("idle", "finished") and d.get("site") is None:
            self.done.clear()                         # a new exam starts
            self.traces.clear()
            self.stim = None
        self.state, self.site, self.message = new_state, d.get("site"), d.get("message", "")

    def on_contact(self, text: str, t: float):
        d = json.loads(text)
        self.contact[d["site"]] = (float(d.get("force", 0.0)), t)
        if d["site"] == "apb":
            self.done.add("apb")                      # recording electrode site checked

    def on_trace(self, text: str, t: float):
        d = json.loads(text)
        site = d["site"]
        self.traces[site] = {"signal": np.asarray(d["signal_mv"], float), "fs": float(d["fs"]),
                             "intensity": float(d.get("intensity_ma", 0.0)),
                             "supramaximal": bool(d.get("supramaximal", True))}
        self.stim = (site, t, float(d.get("intensity_ma", 0.0)))
        self.done.add(site)

    # ------------------------------------------------------------ outputs
    @staticmethod
    def slots() -> List[str]:
        s = ["status", "ring", "spark", "monitor_title"]
        s += [f"done_{k}" for k in SITE_ORDER]
        for c in CHANNELS:
            s += [f"trace_{c}", f"baseline_{c}", f"label_{c}"]
        return s

    def _label(self, site):
        return SHORT.get(site, site or "")

    def status(self, t: float) -> tuple:
        """(text, colour) of the status line."""
        if self.stim and t - self.stim[1] < 2.0:
            site, _, mA = self.stim
            return f"Stimulating {self._label(site)}: {mA:.0f} mA, CMAP recorded", (1.0, 0.85, 0.1, 1.0)
        if self.state == "awaiting_approval":
            return f"Waiting for clinician approval: {self._label(self.site)}", (1.0, 0.5, 0.0, 1.0)
        if self.state == "running" and self.site:
            c = self.contact.get(self.site)
            if c and t - c[1] < 1.5:
                return f"{self._label(self.site)}: probe in contact, {c[0]:.1f} N", (0.1, 0.75, 0.3, 1.0)
            return f"Moving to {self._label(self.site)}", (0.95, 0.95, 0.95, 1.0)
        if self.state == "running":
            return "Exam in progress", (0.95, 0.95, 0.95, 1.0)
        if self.state == "finished":
            return "Exam finished: results in the clinician GUI", (0.1, 0.75, 0.3, 1.0)
        if self.state == "aborting":
            return "ABORT: lifting the probe", (1.0, 0.15, 0.15, 1.0)
        return "Ready: press Start in the clinician GUI", (0.95, 0.95, 0.95, 1.0)

    def shapes(self, t: float) -> Dict[str, Optional[Dict]]:
        out: Dict[str, Optional[Dict]] = {k: None for k in self.slots()}
        text, col = self.status(t)
        out["status"] = {"type": "text", "position": self.status_position, "text": text,
                         "size": 0.045, "color": col}
        # active site ring
        if self.site in self.sites and self.state in ("running", "awaiting_approval"):
            p = np.array(self.sites[self.site])
            c = self.contact.get(self.site)
            if self.state == "awaiting_approval":
                colr = STATE_COLORS["awaiting_approval"]
            elif c and t - c[1] < 1.5:
                colr = STATE_COLORS["contact"]
            else:
                colr = STATE_COLORS["moving"]
            r = 0.022 + 0.006 * np.sin(2 * np.pi * 1.5 * t)
            out["ring"] = {"type": "cylinder", "start": (p + [0, 0, 0.001]).tolist(),
                           "end": (p + [0, 0, 0.004]).tolist(), "radius": float(r), "color": colr}
        # flash at the stimulation
        if self.stim and self.stim[0] in self.sites:
            age = t - self.stim[1]
            if 0 <= age < 0.8:
                p = np.array(self.sites[self.stim[0]])
                d = 0.015 + 0.06 * age
                out["spark"] = {"type": "ellipsoid", "center": (p + [0, 0, 0.01]).tolist(),
                                "size": [d, d, d], "yaw": 0.0, "color": (1.0, 0.95, 0.3, 0.9 * (1 - age / 0.8))}
        for k in SITE_ORDER:
            if k in self.done and k in self.sites and k != self.site:
                p = np.array(self.sites[k])
                out[f"done_{k}"] = {"type": "cylinder", "start": (p + [0, 0, 0.0005]).tolist(),
                                    "end": (p + [0, 0, 0.002]).tolist(), "radius": 0.014,
                                    "color": (0.1, 0.8, 0.3, 0.7)}
        out.update(self.screen_shapes())
        return out

    def screen_shapes(self) -> Dict[str, Optional[Dict]]:
        m = self.monitor
        c, n = np.array(m["center"]), np.array(m["normal"])
        rt, up = np.array(m["right"]), np.array(m["up"])
        w, h = m["width"], m["height"]
        out: Dict[str, Optional[Dict]] = {}
        out["monitor_title"] = {"type": "text", "position": (c + up * (h / 2 + 0.03) + 0.01 * n).tolist(),
                                "text": "MEDIAN_MOTOR:APB", "size": 0.025,
                                "color": (0.1, 0.1, 0.1, 1.0)}
        scale = max([np.max(np.abs(tr["signal"])) for tr in self.traces.values()] + [1e-6])
        for i, ch in enumerate(CHANNELS):
            yc = h / 4 - i * h / 2                     # channel centre on the screen
            base = c + 0.003 * n + up * yc
            x0, x1 = -w / 2 + 0.02, w / 2 - 0.02
            out[f"baseline_{ch}"] = {"type": "line", "width": 0.0015, "color": (0.25, 0.3, 0.35, 1.0),
                                     "points": [(base + rt * x0).tolist(), (base + rt * x1).tolist()]}
            tr = self.traces.get(ch)
            if tr is None:
                out[f"trace_{ch}"] = None
                out[f"label_{ch}"] = None
                continue
            sig = tr["signal"]
            step = max(1, len(sig) // 400)
            sig = sig[::step]
            xs = np.linspace(x0, x1, len(sig))
            ys = sig / scale * (0.38 * h / 2)
            pts = base[None, :] + xs[:, None] * rt[None, :] + ys[:, None] * up[None, :] + 0.001 * n
            out[f"trace_{ch}"] = {"type": "line", "width": 0.003, "color": CHANNEL_COLORS[ch],
                                  "points": pts.tolist()}
            tag = "S1-wrist" if ch == "wrist" else "S2-elbow"
            sup = "" if tr["supramaximal"] else "(submax)"
            out[f"label_{ch}"] = {"type": "text", "size": 0.018, "color": CHANNEL_COLORS[ch],
                                  "position": (base + rt * (x1 - 0.09) + up * (h / 4 - 0.025) + 0.01 * n).tolist(),
                                  "text": f"{tag}:{tr['intensity']:.0f}mA{sup}"}
        return out

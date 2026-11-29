"""Preliminary decision-support classifier for median motor NCS.

Dependency-free (NumPy only) multinomial logistic regression, so it runs on any
ROS 2 machine. A PyTorch 1-D CNN on raw waveforms is provided separately in
``scripts/train_cnn_torch.py`` for the research part of the project.

The output is decision support only. The clinician interprets the study.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .processing import FEATURE_NAMES, NCSResult, analyze_cmap, compute_ncs
from .simulator import (CLASSES, CMAPSimulator, RecordingConditions, SimulationConfig,
                        random_profile)


@dataclass
class SoftmaxClassifier:
    classes: Tuple[str, ...] = CLASSES
    l2: float = 1e-2
    lr: float = 0.2
    epochs: int = 1500
    W: Optional[np.ndarray] = None
    b: Optional[np.ndarray] = None
    mu: Optional[np.ndarray] = None
    sd: Optional[np.ndarray] = None
    fill: Optional[np.ndarray] = None

    # -- helpers ----------------------------------------------------------
    def _prep(self, X: np.ndarray) -> np.ndarray:
        X = np.array(X, dtype=float, copy=True)
        bad = ~np.isfinite(X)
        if bad.any():
            X[bad] = np.take(self.fill, np.nonzero(bad)[1])
        return (X - self.mu) / self.sd

    @staticmethod
    def _softmax(z: np.ndarray) -> np.ndarray:
        z = z - z.max(1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(1, keepdims=True)

    # -- API ----------------------------------------------------------------
    def fit(self, X: np.ndarray, y: Sequence[str]) -> "SoftmaxClassifier":
        X = np.asarray(X, float)
        self.fill = np.nanmedian(np.where(np.isfinite(X), X, np.nan), 0)
        Xf = np.where(np.isfinite(X), X, self.fill)
        self.mu, self.sd = Xf.mean(0), Xf.std(0) + 1e-9
        Z = (Xf - self.mu) / self.sd
        idx = np.array([self.classes.index(c) for c in y])
        Y = np.eye(len(self.classes))[idx]
        n, d = Z.shape
        rng = np.random.default_rng(0)
        self.W = rng.normal(0, 0.01, (d, len(self.classes)))
        self.b = np.zeros(len(self.classes))
        for _ in range(self.epochs):
            P = self._softmax(Z @ self.W + self.b)
            G = (P - Y) / n
            self.W -= self.lr * (Z.T @ G + self.l2 * self.W)
            self.b -= self.lr * G.sum(0)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._softmax(self._prep(np.atleast_2d(X)) @ self.W + self.b)

    def predict(self, X: np.ndarray) -> List[str]:
        return [self.classes[i] for i in self.predict_proba(X).argmax(1)]

    def explain(self, x: np.ndarray, top: int = 3) -> List[Tuple[str, float]]:
        """Per-feature contribution to the predicted class logit."""
        z = self._prep(np.atleast_2d(x))[0]
        k = int(self.predict_proba(x).argmax())
        contrib = z * self.W[:, k]
        order = np.argsort(-np.abs(contrib))[:top]
        return [(FEATURE_NAMES[i], float(contrib[i])) for i in order]

    # -- persistence -----------------------------------------------------
    def to_json(self) -> str:
        return json.dumps({k: (v.tolist() if isinstance(v, np.ndarray) else v)
                           for k, v in self.__dict__.items()})

    @classmethod
    def from_json(cls, s: str) -> "SoftmaxClassifier":
        d = json.loads(s)
        obj = cls(classes=tuple(d["classes"]))
        for k, v in d.items():
            setattr(obj, k, np.array(v) if isinstance(v, list) and k != "classes" else v)
        obj.classes = tuple(d["classes"])
        return obj


def make_dataset(n_per_class: int = 150, seed: int = 0, cond_jitter: bool = True
                 ) -> Tuple[np.ndarray, List[str], List[NCSResult]]:
    """Simulate patients, run the full processing pipeline, return features.

    Each simulated study varies what changes from one real exam to the next:
    the patient (class-specific physiology), the arm length (wrist-elbow
    segment 16-25 cm, distal distance 7.5-8.5 cm), the stimulus intensity
    (supramaximal, 28-40 mA), the camera positioning error of the probe and
    of the recording electrode, and the contact force achieved by the robot.
    """
    rng = np.random.default_rng(seed)
    X, y, res = [], [], []
    for label in CLASSES:
        for _ in range(n_per_class):
            prof = random_profile(label, rng)
            d_dist = float(rng.uniform(0.075, 0.085))
            seg = float(rng.uniform(0.16, 0.25))
            sim = CMAPSimulator(prof, SimulationConfig(seed=int(rng.integers(1 << 31))),
                                distances={"wrist": d_dist, "elbow": d_dist + seg})
            cond = RecordingConditions()
            if cond_jitter:
                cond = RecordingConditions(
                    stim_offset_mm=abs(rng.normal(0, 2.5)),
                    record_offset_mm=abs(rng.normal(0, 2.5)),
                    contact_force_n=float(rng.uniform(1.5, 3.0)),
                    stim_intensity_ma=float(rng.uniform(28.0, 40.0)))
            w, e = sim.record("wrist", cond), sim.record("elbow", cond)
            fw = analyze_cmap(w.signal_mv, w.fs, w.stim_index, "wrist")
            fe = analyze_cmap(e.signal_mv, e.fs, e.stim_index, "elbow")
            r = compute_ncs(fw, fe, seg)
            X.append(r.feature_vector())
            y.append(label)
            res.append(r)
    return np.array(X), y, res


def rule_based(r: NCSResult) -> str:
    """Baseline: map the reference-limit findings directly to a pattern."""
    ab = set(r.abnormal)
    if "slowed forearm conduction velocity" in ab or "possible conduction block" in ab:
        return "demyelinating"
    if "reduced CMAP amplitude" in ab:
        return "axonal"
    if "prolonged distal latency" in ab:
        return "carpal_tunnel"
    return "normal"


def confusion(y_true: Sequence[str], y_pred: Sequence[str],
              classes: Sequence[str] = CLASSES) -> np.ndarray:
    M = np.zeros((len(classes), len(classes)), int)
    for t, p in zip(y_true, y_pred):
        M[classes.index(t), classes.index(p)] += 1
    return M


def train_default(n_per_class: int = 120, seed: int = 0) -> SoftmaxClassifier:
    X, y, _ = make_dataset(n_per_class, seed)
    return SoftmaxClassifier().fit(X, y)


FEATURE_LABELS = {
    "distal_latency_ms": "distal motor latency",
    "distal_amplitude_mv": "CMAP amplitude (wrist)",
    "proximal_amplitude_mv": "CMAP amplitude (elbow)",
    "cv_m_s": "conduction velocity",
    "amp_drop_pct": "amplitude drop elbow vs wrist",
    "area_drop_pct": "area drop elbow vs wrist",
    "duration_ratio": "temporal dispersion (duration ratio)",
    "distal_duration_ms": "CMAP duration (wrist)",
    "distal_area_mv_ms": "CMAP area (wrist)",
}


def summarize_prediction(clf: SoftmaxClassifier, r: NCSResult) -> Dict:
    x = r.feature_vector()
    p = clf.predict_proba(x)[0]
    return {
        "probabilities": {c: float(v) for c, v in zip(clf.classes, p)},
        "top_class": clf.classes[int(p.argmax())],
        "top_features": [[FEATURE_LABELS.get(n, n), round(c, 3)] for n, c in clf.explain(x)],
        "disclaimer": "Preliminary decision support from a model trained on simulated data. "
                      "Not a diagnosis.",
    }

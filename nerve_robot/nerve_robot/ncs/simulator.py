"""Physiological simulator of median-nerve motor conduction (CMAP) recordings.

The model sums the motor-unit action potentials (MUAPs) of the abductor
pollicis brevis (APB). Each motor axon has its own conduction velocity, so
stimulating further from the muscle produces a later, more dispersed and
slightly smaller CMAP, as in real recordings.

The simulator also models the parts of the set-up that the robot affects:

* stimulation-probe misplacement relative to the nerve -> sub-maximal recruitment
* recording-electrode offset from the APB motor point -> lower amplitude and an
  initial positive deflection
* electrode-skin contact quality (from contact force) -> noise / mains pickup
* stimulus artefact, 50 Hz mains interference, baseline drift, ADC saturation

It stands in for a real acquisition system until one is connected. Use
:class:`CMAPSimulator` from the acquisition node or offline scripts.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, Optional

import numpy as np

# --------------------------------------------------------------------------
# Patient / pathology profiles
# --------------------------------------------------------------------------

CLASSES = ("normal", "carpal_tunnel", "demyelinating", "axonal")


@dataclass
class NerveProfile:
    """Parameters describing one patient's median nerve + APB."""

    label: str = "normal"
    n_units: int = 120              # number of excitable motor units
    cv_mean: float = 52.0           # forearm conduction velocity, m/s
    cv_sd: float = 3.5              # spread of fibre velocities, m/s
    distal_cv_ratio: float = 0.75   # distal (tapered) segment velocity ratio
    terminal_delay_ms: float = 1.45 # NMJ + terminal branches
    wrist_extra_delay_ms: float = 0.0  # focal slowing at carpal tunnel
    proximal_block: float = 0.0     # fraction of axons blocked between elbow and wrist
    unit_amp_mv: float = 0.085      # mean MUAP amplitude, mV
    temp_c: float = 32.0            # limb temperature

    def temperature_factor(self) -> float:
        # ~1.5-2 m/s per degree C below 32
        return 1.0 + 0.03 * (self.temp_c - 32.0)


def random_profile(label: str, rng: np.random.Generator) -> NerveProfile:
    """Draw a plausible random patient of a given diagnostic class."""
    p = NerveProfile(
        label=label,
        n_units=int(rng.normal(120, 12)),
        cv_mean=rng.normal(52.0, 2.5),
        cv_sd=abs(rng.normal(3.5, 0.5)),
        terminal_delay_ms=rng.normal(1.45, 0.12),
        unit_amp_mv=abs(rng.normal(0.085, 0.012)),
        temp_c=rng.normal(32.5, 0.7),
    )
    if label == "normal":
        pass
    elif label == "carpal_tunnel":
        p.wrist_extra_delay_ms = rng.uniform(0.3, 3.0)   # mild..severe
        p.n_units = int(p.n_units * rng.uniform(0.6, 1.0))
        p.cv_mean = p.cv_mean * rng.uniform(0.95, 1.0)
    elif label == "demyelinating":
        p.cv_mean = rng.uniform(28.0, 46.0)
        p.cv_sd = rng.uniform(4.5, 6.5)
        p.distal_cv_ratio = rng.uniform(0.55, 0.7)
        p.proximal_block = rng.uniform(0.0, 0.55)
        p.terminal_delay_ms = rng.normal(2.0, 0.3)
    elif label == "axonal":
        p.n_units = int(p.n_units * rng.uniform(0.15, 0.75))
        p.cv_mean = p.cv_mean * rng.uniform(0.85, 0.97)
    else:
        raise ValueError(f"unknown class {label!r}")
    p.n_units = max(p.n_units, 5)
    return p


# --------------------------------------------------------------------------
# Recording conditions (what the robot influences)
# --------------------------------------------------------------------------


@dataclass
class RecordingConditions:
    stim_offset_mm: float = 0.0        # probe distance from nerve trajectory
    record_offset_mm: float = 0.0      # active electrode distance from APB motor point
    contact_force_n: float = 3.0       # electrode/probe-skin force
    stim_intensity_ma: float = 25.0    # stimulus current
    mains_hz: float = 50.0
    adc_range_mv: float = 25.0         # amplifier saturation level


@dataclass
class SimulationConfig:
    fs: float = 20000.0     # Hz
    pre_ms: float = 20.0    # pre-stimulus baseline (>= 1 mains period)
    post_ms: float = 40.0   # post-stimulus window
    seed: Optional[int] = None


# Typical adult anatomy (metres). Distal distance is the standard 8 cm.
DEFAULT_DISTANCES = {"wrist": 0.080, "elbow": 0.080 + 0.235}


def contact_quality(force_n: float) -> float:
    """Map contact force (N) to a 0..1 electrode-skin quality score."""
    return float(np.clip((force_n - 0.5) / 2.5, 0.0, 1.0))


@dataclass
class SimulatedTrace:
    t_ms: np.ndarray
    signal_mv: np.ndarray
    fs: float
    stim_index: int
    site: str
    distance_m: float
    true_onset_ms: float
    clean_mv: Optional[np.ndarray] = None
    meta: Dict[str, float] = field(default_factory=dict)


class CMAPSimulator:
    """Generate CMAP recordings for one simulated patient."""

    def __init__(self, profile: Optional[NerveProfile] = None,
                 config: Optional[SimulationConfig] = None,
                 distances: Optional[Dict[str, float]] = None):
        self.profile = profile or NerveProfile()
        self.cfg = config or SimulationConfig()
        self.distances = dict(distances or DEFAULT_DISTANCES)
        self.rng = np.random.default_rng(self.cfg.seed)
        self._draw_units()

    # fixed per-patient motor-unit population ---------------------------
    def _draw_units(self) -> None:
        p, rng = self.profile, self.rng
        n = p.n_units
        tf = p.temperature_factor()
        cv = rng.normal(p.cv_mean, p.cv_sd, n) * tf
        self.unit_cv = np.clip(cv, 10.0, 80.0)
        self.unit_amp = rng.lognormal(np.log(p.unit_amp_mv), 0.45, n)
        self.unit_term = p.terminal_delay_ms + np.abs(rng.normal(0, 0.15, n))
        # Electrical threshold of each axon (relative). Large/fast axons first.
        order = np.argsort(-self.unit_cv)
        thr = np.empty(n)
        thr[order] = np.linspace(0.25, 0.85, n) + rng.normal(0, 0.04, n)
        self.unit_threshold = thr
        self.unit_blocked = rng.random(n) < p.proximal_block
        # MUAP shape widths vary a little between units
        self.unit_width = rng.normal(1.0, 0.08, n)

    # MUAP template (ms) ---------------------------------------------------
    @staticmethod
    def _muap(t_ms: np.ndarray, width: float) -> np.ndarray:
        """Biphasic MUAP: negative phase then smaller positive phase. Zero for t<0."""
        out = np.zeros_like(t_ms)
        m = t_ms > 0
        t = t_ms[m] / width
        k = 3.0
        tau1, tau2 = 0.9, 2.6
        neg = (t / (k * tau1)) ** k * np.exp(k - t / tau1)
        pos = (t / (k * tau2)) ** k * np.exp(k - t / tau2)
        out[m] = -neg + 0.42 * pos
        return out

    def unit_latencies_ms(self, site: str) -> np.ndarray:
        p = self.profile
        d_dist = self.distances["wrist"]
        lat = d_dist / (self.unit_cv * p.distal_cv_ratio) * 1e3 + self.unit_term
        lat = lat + p.wrist_extra_delay_ms
        if site != "wrist":
            seg = self.distances[site] - d_dist
            lat = lat + seg / self.unit_cv * 1e3
        return lat

    def record(self, site: str, cond: Optional[RecordingConditions] = None) -> SimulatedTrace:
        cond = cond or RecordingConditions()
        cfg, rng, p = self.cfg, self.rng, self.profile
        fs = cfg.fs
        n_pre = int(round(cfg.pre_ms * 1e-3 * fs))
        n_post = int(round(cfg.post_ms * 1e-3 * fs))
        t_ms = (np.arange(-n_pre, n_post) / fs) * 1e3

        # --- recruitment: probe misplacement attenuates effective current
        eff = (cond.stim_intensity_ma / 25.0) * np.exp(-(cond.stim_offset_mm / 9.0) ** 2)
        recruited = self.unit_threshold < eff
        if site != "wrist":
            recruited &= ~self.unit_blocked

        # --- recording electrode off motor point -> amplitude loss
        rec_gain = np.exp(-(cond.record_offset_mm / 18.0) ** 2)

        lat = self.unit_latencies_ms(site)
        # small trial-to-trial jitter
        lat = lat + rng.normal(0, 0.02, lat.shape)
        sig = np.zeros_like(t_ms)
        for i in np.flatnonzero(recruited):
            sig += self.unit_amp[i] * self._muap(t_ms - lat[i], self.unit_width[i])
        sig *= rec_gain

        # initial positive dip when the active electrode is off the motor point
        if cond.record_offset_mm > 8.0 and recruited.any():
            onset = lat[recruited].min()
            dip = 0.04 * (cond.record_offset_mm - 8.0) * np.exp(
                -((t_ms - onset - 0.4) / 0.35) ** 2)
            sig += dip * rec_gain

        true_onset = float(lat[recruited].min()) if recruited.any() else float("nan")
        clean = sig.copy()

        # --- contact quality -> impedance -> noise
        q = contact_quality(cond.contact_force_n)
        imp = 1.0 + 5.0 * (1.0 - q)
        white = rng.normal(0, 0.008 * imp, t_ms.size)
        mains = 0.015 * imp * np.sin(2 * np.pi * cond.mains_hz * t_ms * 1e-3 + rng.uniform(0, 2 * np.pi))
        drift = 0.03 * imp * np.sin(2 * np.pi * rng.uniform(0.3, 1.5) * t_ms * 1e-3 + rng.uniform(0, 2 * np.pi))
        sig = sig + white + mains + drift

        # --- stimulus artefact (larger with poor probe contact)
        a_art = (6.0 + 6.0 * (1.0 - q)) * (cond.stim_intensity_ma / 25.0) * rng.uniform(0.8, 1.2)
        ta = t_ms[t_ms >= 0]
        art = np.zeros_like(t_ms)
        # fast discharge + slower electrode-polarisation tail (same polarity)
        art[t_ms >= 0] = a_art * (np.exp(-ta / 0.2) + 0.04 * np.exp(-ta / 0.7))
        sig = sig + art

        # --- amplifier saturation
        sig = np.clip(sig, -cond.adc_range_mv, cond.adc_range_mv)

        return SimulatedTrace(
            t_ms=t_ms, signal_mv=sig, fs=fs, stim_index=n_pre, site=site,
            distance_m=self.distances[site], true_onset_ms=true_onset, clean_mv=clean,
            meta={"recruited_fraction": float(recruited.mean()),
                  "contact_quality": q, "rec_gain": float(rec_gain)},
        )


def simulate_patient_study(label: str, rng: np.random.Generator,
                           cond: Optional[RecordingConditions] = None,
                           fs: float = 20000.0):
    """Convenience: one random patient, wrist + elbow recordings."""
    prof = random_profile(label, rng)
    sim = CMAPSimulator(prof, SimulationConfig(fs=fs, seed=int(rng.integers(1 << 31))))
    cond = cond or RecordingConditions()
    return prof, sim, sim.record("wrist", cond), sim.record("elbow", cond)


__all__ = [
    "CLASSES", "NerveProfile", "RecordingConditions", "SimulationConfig",
    "SimulatedTrace", "CMAPSimulator", "random_profile", "contact_quality",
    "simulate_patient_study", "DEFAULT_DISTANCES", "replace",
]

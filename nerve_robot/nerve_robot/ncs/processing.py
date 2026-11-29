"""CMAP signal processing: artefact handling, filtering and parameter extraction.

Conventions
-----------
* Signals are in mV, time in ms, stimulus at sample ``stim_index``.
* CMAP onset is a *negative* deflection (displayed upward clinically).
* Amplitude is baseline-to-negative-peak (mV), as in standard motor NCS.

Pipeline (``analyze_cmap``):
1. saturation / artefact check
2. stimulus-artefact blanking + exponential tail subtraction (before filtering,
   so the zero-phase filter does not smear the artefact into the response)
3. mains (50 Hz + harmonics) least-squares removal + zero-phase low-pass
   (a notch / 3 Hz high-pass rings longer than a 45 ms sweep and distorts it;
   on hardware the amplifier's analogue 2 Hz-10 kHz band-pass applies)
4. baseline statistics from the pre-stimulus window
5. onset latency (threshold + back-tracking to baseline), negative peak,
   amplitude, negative-phase duration and area, SNR, quality flags
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

import numpy as np
from scipy import signal as sps

# Commonly used adult reference limits for median motor NCS (APB recording,
# 8 cm distal distance). Labs should replace these with their own.
REFERENCE_LIMITS = {
    "distal_latency_ms_max": 4.4,
    "amplitude_mv_min": 4.0,
    "cv_ms_min": 49.0,
    "amp_drop_pct_max": 50.0,   # elbow vs wrist, suggests conduction block
}


@dataclass
class CMAPFeatures:
    site: str
    onset_ms: float = float("nan")
    neg_peak_ms: float = float("nan")
    amplitude_mv: float = float("nan")
    p2p_mv: float = float("nan")
    duration_ms: float = float("nan")
    area_mv_ms: float = float("nan")
    snr: float = float("nan")
    baseline_sd_mv: float = float("nan")
    flags: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not any(f in self.flags for f in ("no_response", "saturated", "artifact_overlap"))

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class ProcessingConfig:
    notch_hz: float = 50.0
    notch_q: float = 30.0
    lp_hz: float = 5000.0
    blank_ms: float = 1.0
    tail_fit_ms: float = 0.8
    onset_k_sd: float = 4.0
    onset_min_mv: float = 0.05     # detection threshold floor
    onset_floor_mv: float = 0.02   # take-off criterion (deviation from baseline)
    onset_rel_thr: float = 0.05    # detection threshold, fraction of the negative peak
    onset_rel_floor: float = 0.01  # take-off criterion, fraction of the negative peak
    onset_hold_ms: float = 0.4
    search_max_ms: float = 25.0
    min_snr: float = 10.0
    adc_range_mv: float = 25.0


# --------------------------------------------------------------------------
# artefact handling + filtering
# --------------------------------------------------------------------------

def remove_stim_artifact(x: np.ndarray, fs: float, stim_index: int,
                         cfg: ProcessingConfig) -> np.ndarray:
    """Blank the artefact peak and subtract a fitted exponential tail."""
    y = x.astype(float).copy()
    nb = int(round(cfg.blank_ms * 1e-3 * fs))
    nf = int(round(cfg.tail_fit_ms * 1e-3 * fs))
    i0, i1 = stim_index, min(stim_index + nb, y.size - 1)
    pre = np.median(y[max(0, stim_index - int(1e-3 * fs)):stim_index])

    # fit A*exp(-t/tau) on [i1, i1+nf) relative to pre-stimulus level
    seg = y[i1:i1 + nf] - pre
    t = np.arange(seg.size) / fs * 1e3
    if seg.size > 5 and np.all(np.abs(seg) > 1e-6) and np.all(np.sign(seg) == np.sign(seg[0])):
        try:
            b, loga = np.polyfit(t, np.log(np.abs(seg)), 1)
            if b < 0:   # decaying
                tail_t = np.arange(y.size - i1) / fs * 1e3
                tail = np.sign(seg[0]) * np.exp(loga + b * tail_t)
                # only subtract while the model is meaningful (~5 tau)
                tail[tail_t > 5.0 * (-1.0 / b)] = 0.0
                y[i1:] -= tail
        except (np.linalg.LinAlgError, ValueError):
            pass
    # linear interpolation over the blanked window
    y[i0:i1] = np.linspace(pre, y[i1], i1 - i0, endpoint=False)
    return y


def remove_mains(x: np.ndarray, fs: float, stim_index: int, cfg: ProcessingConfig,
                 harmonics: int = 3) -> np.ndarray:
    """Least-squares removal of mains interference (f0 + harmonics).

    A notch filter rings for ~Q/f0 seconds, far longer than a 45 ms sweep, and
    would smear the CMAP. Instead, sine/cosine components (+ a linear trend) are
    fitted on the parts of the sweep that contain no response (pre-stimulus and
    late tail) and subtracted from the whole sweep.
    """
    if not cfg.notch_hz:
        return x
    n = x.size
    t = np.arange(n) / fs
    excl0 = stim_index - int(0.3e-3 * fs)
    if excl0 < int(0.9 * fs / cfg.notch_hz):   # less than ~one period
        return x
    mask = np.zeros(n, bool)
    mask[:excl0] = True
    cols = [np.ones(n), t]
    for h in range(1, harmonics + 1):
        f = h * cfg.notch_hz
        if f < fs / 2:
            cols += [np.sin(2 * np.pi * f * t), np.cos(2 * np.pi * f * t)]
    A = np.stack(cols, 1)
    coef, *_ = np.linalg.lstsq(A[mask], x[mask], rcond=None)
    # subtract mains + linear trend (keeps the response untouched)
    return x - A @ coef


def filter_cmap(x: np.ndarray, fs: float, cfg: ProcessingConfig) -> np.ndarray:
    """Zero-phase low-pass (short impulse response, no latency shift)."""
    lp = min(cfg.lp_hz, 0.45 * fs)
    sos = sps.butter(4, lp, btype="low", fs=fs, output="sos")
    return sps.sosfiltfilt(sos, x)


def remove_baseline_trend(x: np.ndarray, fs: float, stim_index: int) -> np.ndarray:
    """Subtract a linear trend fitted on the pre-stimulus window (slow drift)."""
    n_end = stim_index - int(0.3e-3 * fs)
    if n_end < 20:
        return x - np.median(x[:max(stim_index, 1)])
    t = np.arange(x.size)
    k, c = np.polyfit(t[:n_end], x[:n_end], 1)
    return x - (k * t + c)


def preprocess(x: np.ndarray, fs: float, stim_index: int,
               cfg: Optional[ProcessingConfig] = None) -> np.ndarray:
    cfg = cfg or ProcessingConfig()
    y = remove_baseline_trend(np.asarray(x, float), fs, stim_index)
    y = remove_stim_artifact(y, fs, stim_index, cfg)
    y = remove_mains(y, fs, stim_index, cfg)
    return filter_cmap(y, fs, cfg)


# --------------------------------------------------------------------------
# feature extraction
# --------------------------------------------------------------------------

def analyze_cmap(x: np.ndarray, fs: float, stim_index: int, site: str = "",
                 cfg: Optional[ProcessingConfig] = None,
                 return_filtered: bool = False):
    cfg = cfg or ProcessingConfig()
    feat = CMAPFeatures(site=site)

    raw = np.asarray(x, dtype=float)
    if np.mean(np.abs(raw[stim_index:]) >= 0.999 * cfg.adc_range_mv) > 0.02:
        feat.flags.append("saturated")

    y = preprocess(raw, fs, stim_index, cfg)
    ms = lambda i: (i - stim_index) / fs * 1e3  # noqa: E731

    base_end = stim_index - int(0.5e-3 * fs)
    base = y[:max(base_end, 10)]
    mu, sd = float(np.mean(base)), float(np.std(base))
    yb = y - mu
    feat.baseline_sd_mv = sd

    i_start = stim_index + int(round(cfg.blank_ms * 1e-3 * fs))
    i_end = min(stim_index + int(cfg.search_max_ms * 1e-3 * fs), y.size)
    # Thresholds scale with the response size (as clinical systems do), so a
    # small post-stimulus baseline offset is not mistaken for the take-off of
    # a large CMAP.
    peak = max(-float(np.min(yb[i_start:i_end])), 0.0)
    thr = max(cfg.onset_k_sd * sd, cfg.onset_min_mv, cfg.onset_rel_thr * peak)
    hold = max(int(cfg.onset_hold_ms * 1e-3 * fs), 1)

    below = yb[i_start:i_end] < -thr
    # first run of `hold` consecutive samples below threshold
    run = np.convolve(below.astype(int), np.ones(hold, int), "valid") == hold
    idx = np.flatnonzero(run)
    if idx.size == 0:
        feat.flags.append("no_response")
        return (feat, y) if return_filtered else feat
    i_thr = i_start + int(idx[0])

    # back-track to the last baseline crossing (true take-off)
    # on a lightly smoothed copy so noise does not stop the search early
    k = max(int(0.2e-3 * fs), 1)
    ys = np.convolve(yb, np.ones(k) / k, "same")
    sd_s = float(np.std(ys[:max(base_end, 10)]))
    floor = max(2.0 * sd_s, cfg.onset_floor_mv, cfg.onset_rel_floor * peak)
    i_on = i_thr
    i_min = max(i_start, i_thr - int(3e-3 * fs))
    while i_on > i_min and ys[i_on - 1] < -floor:
        i_on -= 1
    if i_on <= i_start + 1:
        feat.flags.append("artifact_overlap")

    # negative peak within 15 ms of onset
    w_end = min(i_on + int(15e-3 * fs), y.size)
    i_pk = i_on + int(np.argmin(yb[i_on:w_end]))
    amp = -float(yb[i_pk])

    # end of negative phase: return to baseline after peak
    after = np.flatnonzero(yb[i_pk:w_end] >= 0)
    i_neg_end = i_pk + int(after[0]) if after.size else w_end - 1
    pos_peak = float(np.max(yb[i_neg_end:w_end])) if i_neg_end < w_end - 1 else 0.0

    feat.onset_ms = ms(i_on)
    feat.neg_peak_ms = ms(i_pk)
    feat.amplitude_mv = amp
    feat.p2p_mv = amp + max(pos_peak, 0.0)
    feat.duration_ms = (i_neg_end - i_on) / fs * 1e3
    feat.area_mv_ms = float(np.sum(-yb[i_on:i_neg_end]) / fs * 1e3)
    feat.snr = amp / sd if sd > 0 else float("inf")

    # a positive dip before the negative take-off -> active electrode off motor point
    pre_win = yb[max(i_start, i_on - int(1.5e-3 * fs)):i_on]
    if pre_win.size and pre_win.max() > max(4 * sd, 0.1, 0.03 * amp):
        feat.flags.append("initial_positivity")
    if feat.snr < cfg.min_snr:
        feat.flags.append("low_snr")
    return (feat, y) if return_filtered else feat


# --------------------------------------------------------------------------
# study-level parameters
# --------------------------------------------------------------------------

@dataclass
class NCSResult:
    distal: CMAPFeatures
    proximal: Optional[CMAPFeatures]
    segment_distance_m: float
    distal_latency_ms: float
    distal_amplitude_mv: float
    proximal_amplitude_mv: float
    cv_m_s: float
    amp_drop_pct: float
    area_drop_pct: float
    duration_ratio: float
    abnormal: List[str]

    def feature_vector(self) -> np.ndarray:
        return np.array([
            self.distal_latency_ms, self.distal_amplitude_mv, self.proximal_amplitude_mv,
            self.cv_m_s, self.amp_drop_pct, self.area_drop_pct, self.duration_ratio,
            self.distal.duration_ms, self.distal.area_mv_ms,
        ], dtype=float)

    def to_dict(self) -> Dict:
        d = {k: v for k, v in asdict(self).items() if k not in ("distal", "proximal")}
        d["distal"] = self.distal.to_dict()
        d["proximal"] = self.proximal.to_dict() if self.proximal else None
        return d


FEATURE_NAMES = [
    "distal_latency_ms", "distal_amplitude_mv", "proximal_amplitude_mv", "cv_m_s",
    "amp_drop_pct", "area_drop_pct", "duration_ratio", "distal_duration_ms", "distal_area_mv_ms",
]


def compute_ncs(distal: CMAPFeatures, proximal: Optional[CMAPFeatures],
                segment_distance_m: float,
                limits: Dict[str, float] = REFERENCE_LIMITS) -> NCSResult:
    nan = float("nan")
    cv = amp_drop = area_drop = dur_ratio = nan
    p_amp = nan
    if proximal is not None and proximal.ok and distal.ok:
        dt = proximal.onset_ms - distal.onset_ms
        cv = segment_distance_m / (dt * 1e-3) if dt > 0 else nan
        p_amp = proximal.amplitude_mv
        amp_drop = 100.0 * (1.0 - proximal.amplitude_mv / distal.amplitude_mv)
        area_drop = 100.0 * (1.0 - proximal.area_mv_ms / distal.area_mv_ms)
        dur_ratio = proximal.duration_ms / distal.duration_ms
    abnormal = []
    if distal.onset_ms > limits["distal_latency_ms_max"]:
        abnormal.append("prolonged distal latency")
    if distal.amplitude_mv < limits["amplitude_mv_min"]:
        abnormal.append("reduced CMAP amplitude")
    if np.isfinite(cv) and cv < limits["cv_ms_min"]:
        abnormal.append("slowed forearm conduction velocity")
    if np.isfinite(area_drop) and area_drop > limits["amp_drop_pct_max"]:
        abnormal.append("possible conduction block")
    return NCSResult(distal, proximal, segment_distance_m, distal.onset_ms,
                     distal.amplitude_mv, p_amp, cv, amp_drop, area_drop, dur_ratio, abnormal)

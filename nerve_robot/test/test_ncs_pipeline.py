"""Unit tests for the NCS simulator / processing / classifier (no ROS needed).

Run:  cd src/nerve_robot && python3 -m pytest -q test/test_ncs_pipeline.py
"""

import numpy as np
import pytest

from nerve_robot.ncs.simulator import (CLASSES, CMAPSimulator, NerveProfile,
                                       RecordingConditions, SimulationConfig,
                                       random_profile)
from nerve_robot.ncs.processing import (analyze_cmap, compute_ncs, preprocess,
                                        ProcessingConfig)
from nerve_robot.ncs.classifier import SoftmaxClassifier, make_dataset


def _study(profile, cond=None, seed=0):
    sim = CMAPSimulator(profile, SimulationConfig(seed=seed))
    cond = cond or RecordingConditions()
    return sim, sim.record("wrist", cond), sim.record("elbow", cond)


def test_normal_values_within_reference():
    _, w, e = _study(NerveProfile(), seed=3)
    fw = analyze_cmap(w.signal_mv, w.fs, w.stim_index, "wrist")
    fe = analyze_cmap(e.signal_mv, e.fs, e.stim_index, "elbow")
    r = compute_ncs(fw, fe, 0.235)
    assert 2.5 < r.distal_latency_ms < 4.4
    assert r.distal_amplitude_mv > 4.0
    assert 49 < r.cv_m_s < 75
    assert r.abnormal == []


@pytest.mark.parametrize("seed", range(5))
def test_latency_matches_noise_free_reference(seed):
    rng = np.random.default_rng(seed)
    _, w, _ = _study(random_profile("normal", rng), seed=seed)
    noisy = analyze_cmap(w.signal_mv, w.fs, w.stim_index)
    clean = analyze_cmap(w.clean_mv, w.fs, w.stim_index)
    assert abs(noisy.onset_ms - clean.onset_ms) < 0.15
    assert abs(noisy.amplitude_mv - clean.amplitude_mv) / clean.amplitude_mv < 0.05


def test_artifact_does_not_leak_into_baseline():
    _, w, _ = _study(NerveProfile(), RecordingConditions(contact_force_n=1.0), seed=1)
    y = preprocess(w.signal_mv, w.fs, w.stim_index, ProcessingConfig())
    i = w.stim_index
    early = y[i + int(1.2e-3 * w.fs): i + int(2.0e-3 * w.fs)]
    assert np.max(np.abs(early - w.clean_mv[i + int(1.2e-3 * w.fs): i + int(2.0e-3 * w.fs)])) < 0.15


def test_carpal_tunnel_prolongs_distal_latency():
    p = NerveProfile(label="carpal_tunnel", wrist_extra_delay_ms=2.0)
    _, w, e = _study(p, seed=2)
    r = compute_ncs(analyze_cmap(w.signal_mv, w.fs, w.stim_index),
                    analyze_cmap(e.signal_mv, e.fs, e.stim_index), 0.235)
    assert "prolonged distal latency" in r.abnormal
    assert r.cv_m_s > 49  # forearm segment spared


def test_misplaced_probe_reduces_amplitude():
    sim = CMAPSimulator(NerveProfile(), SimulationConfig(seed=0))
    good = analyze_cmap(*_args(sim.record("wrist", RecordingConditions(stim_offset_mm=0))))
    bad = analyze_cmap(*_args(sim.record("wrist", RecordingConditions(stim_offset_mm=10))))
    assert bad.amplitude_mv < 0.8 * good.amplitude_mv


def test_no_response_flag():
    sim = CMAPSimulator(NerveProfile(), SimulationConfig(seed=0))
    tr = sim.record("wrist", RecordingConditions(stim_intensity_ma=0.1))
    f = analyze_cmap(tr.signal_mv, tr.fs, tr.stim_index)
    assert "no_response" in f.flags and not f.ok


def test_classifier_beats_chance_and_roundtrips():
    Xtr, ytr, _ = make_dataset(40, seed=10)
    Xte, yte, _ = make_dataset(20, seed=11)
    clf = SoftmaxClassifier(epochs=800).fit(Xtr, ytr)
    acc = np.mean(np.array(clf.predict(Xte)) == np.array(yte))
    assert acc > 0.8 > 1.0 / len(CLASSES)
    clf2 = SoftmaxClassifier.from_json(clf.to_json())
    assert clf2.predict(Xte) == clf.predict(Xte)


def _args(tr):
    return tr.signal_mv, tr.fs, tr.stim_index

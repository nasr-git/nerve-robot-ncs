"""NCS analysis node.

Subscribes to /ncs/trace (one CMAP recording per stimulation site). For each
recording it extracts the CMAP parameters (onset latency, amplitude, duration,
area, SNR, quality flags). Once both the wrist and elbow recordings exist, it
computes the study-level values:

* distal motor latency (DML)
* CMAP amplitude at wrist and elbow, amplitude/area drop
* forearm conduction velocity = robot-measured wrist->elbow distance / latency
  difference

and compares them with reference limits. A classifier trained on simulated
studies (train_classifier) then suggests the most likely pattern (normal,
carpal tunnel, demyelinating, axonal) with probabilities and the features that
drove it. This is decision support only.

Published:  /ncs/results (std_msgs/String, JSON)
Saved:      <output_dir>/exam_<date_time>/ results.json, traces.csv, cmap.png
"""

import csv
import json
import math
import os
from datetime import datetime

import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from ament_index_python.packages import get_package_share_directory

from nerve_robot.ncs.classifier import SoftmaxClassifier, summarize_prediction
from nerve_robot.ncs.processing import REFERENCE_LIMITS, analyze_cmap, compute_ncs


def clean(obj):
    """Make an object JSON-safe (NaN -> None, numpy -> python)."""
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not math.isfinite(v) else round(v, 4)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


class NCSAnalysis(Node):
    def __init__(self):
        super().__init__("ncs_analysis")
        self.declare_parameter("output_dir", os.path.expanduser("~/nerve_exams"))
        self.declare_parameter("save", True)
        self.out_dir = os.path.expanduser(self.get_parameter("output_dir").value)
        self.save = bool(self.get_parameter("save").value)
        default_model = os.path.join(get_package_share_directory("nerve_robot"),
                                     "config", "ncs_classifier.json")
        self.declare_parameter("model_file", default_model)
        self.clf = None
        model_file = os.path.expanduser(self.get_parameter("model_file").value)
        try:
            with open(model_file) as f:
                self.clf = SoftmaxClassifier.from_json(f.read())
            self.get_logger().info(f"Pattern classifier loaded from {model_file}")
        except (OSError, ValueError, KeyError) as e:
            self.get_logger().warn(f"No classifier ({e}); results without pattern suggestion")
        self.traces = {}        # site -> (msg dict, features, filtered signal)
        self.create_subscription(String, "/ncs/trace", self.on_trace, 10)
        self.result_pub = self.create_publisher(String, "/ncs/results", 10)
        self.get_logger().info("NCS analysis ready, waiting for recordings on /ncs/trace")

    def on_trace(self, msg):
        d = json.loads(msg.data)
        site = d["site"]
        if site == "wrist" and "elbow" in self.traces:
            self.traces = {}    # a new study starts
        x = np.asarray(d["signal_mv"], float)
        feat, filt = analyze_cmap(x, d["fs"], d["stim_index"], site, return_filtered=True)
        self.traces[site] = (d, feat, filt)
        self.get_logger().info(
            f"[{site}] onset {feat.onset_ms:.2f} ms, amplitude {feat.amplitude_mv:.2f} mV, "
            f"duration {feat.duration_ms:.2f} ms, SNR {feat.snr:.0f}"
            + (f", flags: {', '.join(feat.flags)}" if feat.flags else ""))
        self.result_pub.publish(String(data=json.dumps(clean(
            {"type": "site", "site": site, "features": feat.to_dict(),
             "intensity_ma": d["intensity_ma"], "contact_force_n": d["contact_force_n"]}))))
        if "wrist" in self.traces and "elbow" in self.traces:
            self.finish_study()

    def finish_study(self):
        dw, fw, yw = self.traces["wrist"]
        de, fe, ye = self.traces["elbow"]
        seg = math.dist(dw["stim_position"], de["stim_position"])
        r = compute_ncs(fw, fe, seg)
        lim = REFERENCE_LIMITS

        lines = [
            "=========== MEDIAN MOTOR NERVE CONDUCTION STUDY ===========",
            f" Distal motor latency : {r.distal_latency_ms:6.2f} ms   (normal <= {lim['distal_latency_ms_max']} ms)",
            f" Amplitude wrist      : {r.distal_amplitude_mv:6.2f} mV   (normal >= {lim['amplitude_mv_min']} mV)",
            f" Amplitude elbow      : {r.proximal_amplitude_mv:6.2f} mV",
            f" Elbow-wrist distance : {seg * 100:6.1f} cm   (measured by the robot)",
            f" Conduction velocity  : {r.cv_m_s:6.1f} m/s  (normal >= {lim['cv_ms_min']} m/s)",
            f" Area drop elbow/wrist: {r.area_drop_pct:6.1f} %    (block if > {lim['amp_drop_pct_max']} %)",
            " Interpretation       : " + ("; ".join(r.abnormal) if r.abnormal else "within normal limits"),
            "===========================================================",
        ]
        classification = None
        if self.clf is not None:
            classification = summarize_prediction(self.clf, r)
            p = classification["probabilities"]
            lines.insert(-1, " Pattern suggestion   : " + classification["top_class"]
                         + f" ({p[classification['top_class']] * 100:.0f}%)   "
                         + ", ".join(f"{k} {v * 100:.0f}%" for k, v in p.items()))
        for ln in lines:
            self.get_logger().info(ln)

        result = clean({
            "type": "study",
            "time": datetime.now().isoformat(timespec="seconds"),
            "segment_distance_m": seg,
            **r.to_dict(),
            "reference_limits": lim,
            "acquisition": {s: {k: self.traces[s][0][k] for k in
                                ("intensity_ma", "supramaximal", "ramp", "contact_force_n",
                                 "stim_position", "stim_offset_mm", "record_offset_mm")}
                            for s in ("wrist", "elbow")},
            "sim_truth": {s: self.traces[s][0].get("sim_truth") for s in ("wrist", "elbow")},
            "classification": classification,
        })
        if self.save:
            folder = self.save_study(result)
            result["folder"] = folder
        self.result_pub.publish(String(data=json.dumps(result)))

    def save_study(self, result):
        folder = os.path.join(self.out_dir, "exam_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "results.json"), "w") as f:
            json.dump(result, f, indent=2)

        dw, fw, yw = self.traces["wrist"]
        de, fe, ye = self.traces["elbow"]
        fs, i0 = dw["fs"], dw["stim_index"]
        t = (np.arange(len(dw["signal_mv"])) - i0) / fs * 1000.0
        with open(os.path.join(folder, "traces.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["time_ms", "wrist_raw_mv", "elbow_raw_mv", "wrist_filtered_mv", "elbow_filtered_mv"])
            for row in zip(t, dw["signal_mv"], de["signal_mv"], yw, ye):
                w.writerow([f"{v:.5f}" for v in row])

        try:
            self.plot(folder, t, (fw, yw), (fe, ye), result)
        except Exception as e:  # noqa: BLE001  (plotting must never stop the exam)
            self.get_logger().warn(f"Could not draw the plot: {e}")
        self.get_logger().info(f"Study saved in {folder}")
        return folder

    def plot(self, folder, t, wrist, elbow, result):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
        for ax, (feat, y), name, color in zip(axes, (wrist, elbow), ("Wrist (S1)", "Elbow (S2)"),
                                              ("#d97706", "#2563eb")):
            # clinical convention: negative deflection displayed upward
            ax.plot(t, -y, color=color, lw=1.2)
            ax.axhline(0, color="#999", lw=0.6)
            if feat.ok:
                ax.axvline(feat.onset_ms, color="#16a34a", ls="--", lw=1)
                ax.plot(feat.neg_peak_ms, feat.amplitude_mv, "v", color="#dc2626")
                ax.text(feat.onset_ms + 0.4, feat.amplitude_mv * 0.9,
                        f"onset {feat.onset_ms:.2f} ms\namp {feat.amplitude_mv:.2f} mV", fontsize=9)
            ax.set_ylabel("mV (neg. up)")
            ax.set_title(name, loc="left", fontsize=10)
            ax.set_xlim(-2, 30)
        axes[-1].set_xlabel("time after stimulus (ms)")
        cv = result.get("cv_m_s")
        dml = result.get("distal_latency_ms")
        cv_txt = f"{cv:.1f} m/s" if cv is not None else "n/a"
        dml_txt = f"{dml:.2f} ms" if dml is not None else "n/a"
        fig.suptitle(f"Median motor NCS (APB): DML {dml_txt}, CV {cv_txt}")
        fig.tight_layout()
        fig.savefig(os.path.join(folder, "cmap.png"), dpi=130)
        plt.close(fig)


def main(args=None):
    rclpy.init(args=args)
    node = NCSAnalysis()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

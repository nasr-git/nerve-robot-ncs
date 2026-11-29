"""Simulated electrophysiological acquisition (stimulator + amplifier).

Listens to /exam/site_contact, published by site_motion when the probe has
reached contact force at a site:

* "apb"           -> the active recording electrode is placed there; its position
                     is stored.
* "wrist"/"elbow" -> stimulate at the probe position and record the CMAP at the
                     recording electrode.

Each stimulation uses a supramaximal search, as clinicians do: the current is
increased step by step until the CMAP amplitude stops growing (plateau), then
the recorded response is taken at 120 % of that intensity.

The simulated patient (normal / carpal_tunnel / demyelinating / axonal) is set
with the ``patient`` parameter. The robot's actual positions feed the
simulation: the nerve distances, the probe offset from the nerve (sub-maximal
stimulation if misplaced) and the contact force (noise level).

Published: /ncs/trace (std_msgs/String, JSON) one recording per stimulation site.
On hardware this node is replaced by the driver of the real EMG/NCS system.
"""

import json
import math
import os

import numpy as np
import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import WrenchStamped
from rclpy.node import Node
from rclpy.time import Time
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener

from nerve_robot.contact_sensor_sim import rotate
from nerve_robot.vision import arm_from_seed
from nerve_robot.ncs.processing import analyze_cmap
from nerve_robot.ncs.simulator import (CLASSES, CMAPSimulator, RecordingConditions,
                                       SimulationConfig, random_profile)


def dist(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def hdist(a, b):
    """Horizontal (x, y) distance."""
    return math.hypot(a[0] - b[0], a[1] - b[1])


class AcquisitionSim(Node):
    def __init__(self):
        super().__init__("ncs_acquisition_sim")
        default_file = os.path.join(
            get_package_share_directory("nerve_robot"), "config", "exam_scene.yaml")
        self.declare_parameter("scene_file", default_file)
        self.declare_parameter("patient", "normal")
        self.declare_parameter("seed", 7)
        self.declare_parameter("tool_link", "panda_link8")
        self.declare_parameter("tcp_offset", 0.1034)
        self.declare_parameter("probe_length", 0.025)
        self.declare_parameter("intensity_start", 5.0)     # mA
        self.declare_parameter("intensity_step", 5.0)      # mA
        self.declare_parameter("intensity_max", 50.0)      # mA, safety limit
        self.declare_parameter("plateau_pct", 5.0)         # amplitude change that means "plateau"
        self.declare_parameter("supramaximal_factor", 1.2)
        self.declare_parameter("arm_seed", 0)               # patient arm (same as camera/scene)

        g = lambda n: self.get_parameter(n).value  # noqa: E731
        with open(g("scene_file"), "r") as f:
            self.cfg = yaml.safe_load(f)
        self.frame = self.cfg["frame_id"]
        self.tool = g("tool_link")
        self.tip_offset = float(g("tcp_offset")) + float(g("probe_length"))
        self.i0 = float(g("intensity_start"))
        self.di = float(g("intensity_step"))
        self.imax = float(g("intensity_max"))
        self.plateau = float(g("plateau_pct")) / 100.0
        self.supra = float(g("supramaximal_factor"))

        # true anatomical sites (nerve / motor point) of this patient's arm: the
        # robot's error relative to these drives sub-maximal stimulation and
        # recording-electrode offset in the simulation
        self.truth = {k: [float(c) for c in v]
                      for k, v in arm_from_seed(int(g("arm_seed"))).true_landmarks().items()}
        patient = g("patient")
        if patient not in CLASSES:
            self.get_logger().warn(f"Unknown patient '{patient}', using 'normal'. Options: {CLASSES}")
            patient = "normal"
        rng = np.random.default_rng(int(g("seed")))
        self.profile = random_profile(patient, rng)
        self.sim = CMAPSimulator(self.profile, SimulationConfig(seed=int(g("seed"))))
        self.get_logger().info(f"Simulated patient: {patient} (seed {g('seed')})")

        self.rec_pos = None            # recording electrode position (m)
        self.stim_pos = {}             # site -> stimulation position (m)
        self.force = 0.0

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_subscription(WrenchStamped, "/probe/wrench", self.on_wrench, 10)
        self.create_subscription(String, "/exam/site_contact", self.on_contact, 10)
        self.trace_pub = self.create_publisher(String, "/ncs/trace", 10)

    # ------------------------------------------------------------------
    def on_wrench(self, msg):
        self.force = msg.wrench.force.z

    def tip_position(self):
        try:
            tf = self.tf_buffer.lookup_transform(self.frame, self.tool, Time())
        except TransformException as e:
            self.get_logger().error(f"TF lookup failed: {e}")
            return None
        tr, rq = tf.transform.translation, tf.transform.rotation
        d = rotate((rq.x, rq.y, rq.z, rq.w), (0.0, 0.0, self.tip_offset))
        return (tr.x + d[0], tr.y + d[1], tr.z + d[2])

    def planned(self, site):
        """True position of the site (nerve under the wrist/elbow, APB motor point)."""
        return self.truth[site]

    def on_contact(self, msg):
        try:
            site = json.loads(msg.data)["site"]
        except (ValueError, KeyError):
            site = msg.data.strip()
        tip = self.tip_position()
        if tip is None:
            return
        if site == "apb":
            self.rec_pos = tip
            off = hdist(tip, self.planned("apb")) * 1000
            self.get_logger().info(
                f"Recording electrode placed on APB (offset from motor point {off:.1f} mm, "
                f"force {self.force:.2f} N)")
        elif site in ("wrist", "elbow"):
            self.stim_pos[site] = tip
            self.stimulate(site, tip)
        else:
            self.get_logger().info(f"Contact at '{site}': nothing to record")

    # ------------------------------------------------------------------
    def stimulate(self, site, tip):
        if self.rec_pos is None:
            self.get_logger().warn("No recording electrode placed yet, assuming the APB motor point")
            self.rec_pos = tuple(self.planned("apb"))

        # nerve path distances from the recording electrode (simulation truth)
        d_wrist = (dist(self.stim_pos["wrist"], self.rec_pos)
                   if "wrist" in self.stim_pos else self.sim.distances["wrist"])
        self.sim.distances["wrist"] = d_wrist
        if site == "elbow":
            seg = (dist(tip, self.stim_pos["wrist"]) if "wrist" in self.stim_pos
                   else dist(tip, self.rec_pos) - d_wrist)
            self.sim.distances["elbow"] = d_wrist + seg

        stim_off = hdist(tip, self.planned(site)) * 1000.0
        rec_off = hdist(self.rec_pos, self.planned("apb")) * 1000.0
        force = self.force

        def record(intensity):
            cond = RecordingConditions(stim_offset_mm=stim_off, record_offset_mm=rec_off,
                                       contact_force_n=max(force, 0.0), stim_intensity_ma=intensity)
            return self.sim.record(site, cond)

        # supramaximal search
        ramp, prev, intensity = [], None, self.i0
        found = False
        while intensity <= self.imax:
            tr = record(intensity)
            feat = analyze_cmap(tr.signal_mv, tr.fs, tr.stim_index, site)
            amp = feat.amplitude_mv if feat.ok else 0.0
            ramp.append([intensity, round(amp, 3)])
            if prev is not None and prev > 0.3 and abs(amp - prev) / prev < self.plateau:
                found = True
                break
            prev = amp
            intensity += self.di
        final_i = min(intensity * self.supra, self.imax)
        if not found:
            self.get_logger().warn(f"[{site}] no amplitude plateau up to {self.imax:.0f} mA "
                                   "(probe misplaced or severe pathology?)")
        tr = record(final_i)

        msg = {
            "site": site,
            "fs": tr.fs,
            "stim_index": tr.stim_index,
            "signal_mv": [round(float(v), 5) for v in tr.signal_mv],
            "intensity_ma": final_i,
            "supramaximal": found,
            "ramp": ramp,
            "contact_force_n": round(force, 3),
            "stim_position": list(tip),
            "recording_position": list(self.rec_pos),
            "stim_offset_mm": round(stim_off, 2),
            "record_offset_mm": round(rec_off, 2),
            "sim_truth": {"patient": self.profile.label,
                          "distance_m": self.sim.distances[site],
                          "true_onset_ms": tr.true_onset_ms},
        }
        self.trace_pub.publish(String(data=json.dumps(msg)))
        self.get_logger().info(
            f"[{site}] stimulated: plateau after {len(ramp)} steps, recorded at {final_i:.0f} mA, "
            f"probe offset from nerve {stim_off:.1f} mm, force {force:.2f} N")


def main(args=None):
    rclpy.init(args=args)
    node = AcquisitionSim()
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

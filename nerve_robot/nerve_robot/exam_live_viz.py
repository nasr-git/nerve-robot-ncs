"""Live RViz display of the examination (visual only, nothing here moves the robot).

Publishes on /exam/patient_markers (same MarkerArray display as the room):
  * ns "exam_probe": bipolar stimulator held by the robot (frame panda_link8)
  * ns "exam_live":  status line, active-site ring, stimulation flash,
                     recorded sites, CMAPs on the NCS machine's screen

Subscribes: /exam/sites, /exam/state, /exam/site_contact, /ncs/trace (std_msgs/String JSON)
"""

import os

import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from builtin_interfaces.msg import Time
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray

from nerve_robot.exam_live import LiveState
from nerve_robot.patient_model import monitor_frame, probe_shapes
from nerve_robot.scene_node import shape_marker
from nerve_robot.vision import arm_from_seed


class ExamLiveViz(Node):
    def __init__(self):
        super().__init__("exam_live_viz")
        default_file = os.path.join(
            get_package_share_directory("nerve_robot"), "config", "exam_scene.yaml")
        self.declare_parameter("scene_file", default_file)
        self.declare_parameter("arm_seed", 0)
        self.declare_parameter("tool_link", "panda_link8")
        # status line above the patient ("Ready: press Start ..."); off by default for recordings
        self.declare_parameter("show_status", False)
        with open(self.get_parameter("scene_file").value, "r") as f:
            self.cfg = yaml.safe_load(f)
        self.frame = self.cfg["frame_id"]
        self.tool = self.get_parameter("tool_link").value
        self.show_status = bool(self.get_parameter("show_status").value)
        arm = arm_from_seed(int(self.get_parameter("arm_seed").value))
        mid = arm.arm_to_world(arm.length * 0.6, 0.0, 0.38).tolist()   # above the forearm
        self.live = LiveState(monitor_frame(self.cfg["table"]), mid)
        self.slot_ids = {name: i for i, name in enumerate(LiveState.slots())}

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub = self.create_publisher(MarkerArray, "/exam/patient_markers", latched)
        self.create_subscription(String, "/exam/sites", self.on_sites, latched)
        self.create_subscription(String, "/exam/state", lambda m: self.live.on_state(m.data, self.now()), 10)
        self.create_subscription(String, "/exam/site_contact", lambda m: self.live.on_contact(m.data, self.now()), 10)
        self.create_subscription(String, "/ncs/trace", lambda m: self.live.on_trace(m.data, self.now()), 10)
        self.probe = self.build_probe()
        self.create_timer(0.1, self.tick)
        self.get_logger().info("Live exam display on /exam/patient_markers (probe, status, CMAP screen)")

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_sites(self, msg):
        try:
            self.live.on_sites(msg.data)
        except Exception as e:  # noqa: BLE001
            self.get_logger().warn(f"bad /exam/sites message: {e}")

    def build_probe(self):
        markers = []
        for i, sh in enumerate(probe_shapes()):
            m = shape_marker(sh, self.tool, i)
            m.ns = "exam_probe"
            m.frame_locked = True
            m.header.stamp = Time()          # use the latest TF of the robot hand
            markers.append(m)
        return markers

    def tick(self):
        arr = MarkerArray()
        arr.markers.extend(self.probe)
        stamp = self.get_clock().now().to_msg()
        for name, sh in self.live.shapes(self.now()).items():
            if name == "status" and not self.show_status:
                sh = None                      # hidden: send DELETE so no text is left in RViz
            if sh is None:
                m = Marker()
                m.header.frame_id = self.frame
                m.ns, m.id, m.action = "exam_live", self.slot_ids[name], Marker.DELETE
            else:
                m = shape_marker(sh, self.frame, self.slot_ids[name])
                m.ns = "exam_live"
                m.header.stamp = stamp
                if len(sh["color"]) > 3:
                    m.color.a = float(sh["color"][3])
            arr.markers.append(m)
        self.pub.publish(arr)


def main(args=None):
    rclpy.init(args=args)
    node = ExamLiveViz()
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

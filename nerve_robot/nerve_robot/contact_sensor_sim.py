"""Simulated probe contact-force sensor.

Models a spring-loaded electrode probe mounted on the gripper, pointing down
along the tool axis. The node looks up the tool pose from TF, computes how far
the probe tip is pressed into the skin (skin surface from the parametric patient arm) and
publishes the contact force:

    force = stiffness * compression   (+ small noise)

Published:
  /probe/wrench   geometry_msgs/WrenchStamped   force.z = contact force (N, >= 0)
  /probe/marker   visualization_msgs/Marker     the probe, grey / green / red

On the real Franka this node is replaced by the robot's measured external
force (franka_ros2 publishes it), and the rest of the system stays the same.
"""

import os
import random

import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import WrenchStamped
from rclpy.node import Node
from rclpy.time import Time
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker

from nerve_robot.vision import arm_from_seed, skin_height_world


def rotate(q, v):
    """Rotate vector v by quaternion q = (x, y, z, w)."""
    x, y, z, w = q
    vx, vy, vz = v
    # t = 2 * cross(q.xyz, v)
    tx = 2 * (y * vz - z * vy)
    ty = 2 * (z * vx - x * vz)
    tz = 2 * (x * vy - y * vx)
    return (vx + w * tx + (y * tz - z * ty),
            vy + w * ty + (z * tx - x * tz),
            vz + w * tz + (x * ty - y * tx))


class SkinModel:
    """Height of the top surface (table, forearm, hand) at a given (x, y),
    from the parametric patient arm shared with the camera and the scene."""

    def __init__(self, cfg, arm):
        t = cfg["table"]
        self.table_top = t["center"][2] + t["size"][2] / 2
        self.arm = arm

    def height(self, x, y):
        return max(self.table_top, skin_height_world(self.arm, x, y))


class ContactSensorSim(Node):
    def __init__(self):
        super().__init__("contact_sensor_sim")
        default_file = os.path.join(
            get_package_share_directory("nerve_robot"), "config", "exam_scene.yaml")
        self.declare_parameter("scene_file", default_file)
        self.declare_parameter("tool_link", "panda_link8")
        self.declare_parameter("tcp_offset", 0.1034)     # link8 -> between fingertips
        self.declare_parameter("probe_length", 0.025)    # probe tip below the TCP
        self.declare_parameter("stiffness", 500.0)       # N/m (spring + soft tissue)
        self.declare_parameter("noise", 0.05)            # N, standard deviation
        self.declare_parameter("rate", 100.0)            # Hz
        self.declare_parameter("arm_seed", 0)            # patient arm (same as camera/scene)

        g = lambda n: self.get_parameter(n).value  # noqa: E731
        with open(g("scene_file"), "r") as f:
            cfg = yaml.safe_load(f)
        self.frame = cfg["frame_id"]
        self.skin = SkinModel(cfg, arm_from_seed(int(g("arm_seed"))))
        self.tool = g("tool_link")
        self.tcp = float(g("tcp_offset"))
        self.probe = float(g("probe_length"))
        self.k = float(g("stiffness"))
        self.noise = float(g("noise"))

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.pub = self.create_publisher(WrenchStamped, "/probe/wrench", 10)
        self.marker_pub = self.create_publisher(Marker, "/probe/marker", 10)
        self.create_timer(1.0 / float(g("rate")), self.update)
        self.warned = False
        self.get_logger().info(
            f"Simulated probe: length {self.probe * 1000:.0f} mm, stiffness {self.k:.0f} N/m")

    def update(self):
        try:
            tf = self.tf_buffer.lookup_transform(self.frame, self.tool, Time())
        except TransformException as e:
            if not self.warned:
                self.get_logger().warn(f"Waiting for TF {self.frame} -> {self.tool}: {e}")
                self.warned = True
            return
        tr, rq = tf.transform.translation, tf.transform.rotation
        q = (rq.x, rq.y, rq.z, rq.w)
        # probe tip = link8 origin + (tcp + probe) along the tool z axis
        d = rotate(q, (0.0, 0.0, self.tcp + self.probe))
        tip = (tr.x + d[0], tr.y + d[1], tr.z + d[2])
        compression = max(0.0, self.skin.height(tip[0], tip[1]) - tip[2])
        compression = min(compression, self.probe)      # probe fully retracted
        force = self.k * compression
        if force > 0.0:
            force = max(0.0, force + random.gauss(0.0, self.noise))

        msg = WrenchStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.tool
        msg.wrench.force.z = float(force)
        self.pub.publish(msg)
        self.publish_marker(force)

    def publish_marker(self, force):
        m = Marker()
        m.header.frame_id = self.tool
        m.ns = "probe"
        m.id = 0
        m.type = Marker.CYLINDER
        m.action = Marker.ADD
        m.frame_locked = True
        m.pose.position.z = self.tcp + self.probe / 2
        m.pose.orientation.w = 1.0
        m.scale.x = m.scale.y = 0.008
        m.scale.z = self.probe
        if force < 0.3:
            m.color.r, m.color.g, m.color.b = 0.7, 0.7, 0.7      # no contact
        elif force <= 5.0:
            m.color.r, m.color.g, m.color.b = 0.1, 0.9, 0.1      # good contact
        else:
            m.color.r, m.color.g, m.color.b = 1.0, 0.1, 0.1      # too much force
        m.color.a = 1.0
        self.marker_pub.publish(m)


def main(args=None):
    rclpy.init(args=args)
    node = ContactSensorSim()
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

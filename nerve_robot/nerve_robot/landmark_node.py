"""Camera-based landmark localisation node.

A simulated RGB-D camera above the table looks down at the patient's forearm
(parametric model chosen with ``arm_seed``). The image is processed with
OpenCV (nerve_robot/vision.py): skin segmentation -> forearm axis -> wrist
crease -> thumb side -> the three median-nerve sites, back-projected to 3-D
with the depth image.

Published:
  /exam/sites            std_msgs/String (JSON, latched)  site positions for the robot
  /exam/site_markers     visualization_msgs/MarkerArray   detected sites (coloured),
                         true sites (small white, simulation only), camera
  /camera/color/image_raw      sensor_msgs/Image  bgr8
  /camera/landmarks/image      sensor_msgs/Image  bgr8, annotated detection
  /camera/depth/image_raw      sensor_msgs/Image  32FC1, metres

Parameters:
  arm_seed    0 = nominal arm, any other number = a different individual arm
  use_camera  true: robot targets = camera detections; false: ground truth
On hardware, render_rgbd() is replaced by the RealSense image topics.
"""

import json
import os

import numpy as np
import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Point
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import Image
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray

from nerve_robot.exam_live import rviz_text
from nerve_robot.vision import (SITES, Camera, arm_from_seed, detect_landmarks,
                                localisation_errors, render_rgbd)


def to_image_msg(arr, encoding, stamp, frame="camera"):
    msg = Image()
    msg.header.stamp = stamp
    msg.header.frame_id = frame
    msg.height, msg.width = int(arr.shape[0]), int(arr.shape[1])
    msg.encoding = encoding
    msg.is_bigendian = 0
    arr = np.ascontiguousarray(arr)
    msg.step = int(arr.strides[0])
    msg.data = arr.tobytes()
    return msg


class LandmarkNode(Node):
    def __init__(self):
        super().__init__("landmark_node")
        default_file = os.path.join(
            get_package_share_directory("nerve_robot"), "config", "exam_scene.yaml")
        self.declare_parameter("scene_file", default_file)
        self.declare_parameter("arm_seed", 0)
        self.declare_parameter("use_camera", True)
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        with open(g("scene_file"), "r") as f:
            self.cfg = yaml.safe_load(f)
        self.frame = self.cfg["frame_id"]
        seed = int(g("arm_seed"))
        use_camera = bool(g("use_camera"))

        cam_cfg = self.cfg.get("camera", {})
        self.cam = Camera(position=tuple(cam_cfg.get("position", (0.45, 0.0, 0.85))))
        self.arm = arm_from_seed(seed)
        self.truth = self.arm.true_landmarks()

        self.get_logger().info(f"Rendering RGB-D view of patient arm (arm_seed {seed})...")
        rng = np.random.default_rng(seed + 12345)
        self.color, self.depth = render_rgbd(self.arm, self.cam, rng=rng)
        det = detect_landmarks(self.color, self.depth, self.cam)
        self.debug = det.debug if det.debug is not None else self.color

        sites, normals, errors = {}, {}, {}
        if det.ok:
            errors = localisation_errors(det, self.arm)
            self.get_logger().info("Landmark detection OK. Error vs ground truth (simulation only):")
            for k in SITES:
                self.get_logger().info(f"   {k:6s} {errors[k]:5.1f} mm")
        else:
            self.get_logger().error(f"Landmark detection FAILED: {det.message}")

        if use_camera and det.ok:
            source = "camera"
            for k in SITES:
                sites[k] = [float(v) for v in det.points[k]]
                normals[k] = [float(v) for v in det.normals[k]]
        else:
            source = "ground_truth"
            if use_camera:
                self.get_logger().warn("Falling back to ground-truth sites")
            for k in SITES:
                sites[k] = [float(v) for v in self.truth[k]]
                normals[k] = [0.0, 0.0, 1.0]

        meta = self.cfg.get("sites", {})
        payload = {"frame_id": self.frame, "source": source, "arm_seed": seed, "sites": {}}
        for k in SITES:
            m = meta.get(k, {})
            payload["sites"][k] = {
                "position": sites[k], "normal": normals[k],
                "label": m.get("label", k), "color": m.get("color", [1.0, 1.0, 1.0]),
                "error_mm": round(errors[k], 2) if k in errors else None,
            }
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.sites_pub = self.create_publisher(String, "/exam/sites", latched)
        self.sites_msg = String(data=json.dumps(payload))
        self.sites_pub.publish(self.sites_msg)
        self.payload = payload
        self.get_logger().info(f"Published {len(sites)} sites on /exam/sites (source: {source})")

        self.marker_pub = self.create_publisher(MarkerArray, "/exam/site_markers", latched)
        self.img_pub = self.create_publisher(Image, "/camera/color/image_raw", 1)
        self.dbg_pub = self.create_publisher(Image, "/camera/landmarks/image", 1)
        self.depth_pub = self.create_publisher(Image, "/camera/depth/image_raw", 1)
        self.create_timer(1.0, self.publish_all)
        self.publish_all()

    # ------------------------------------------------------------------
    def publish_all(self):
        stamp = self.get_clock().now().to_msg()
        self.sites_pub.publish(self.sites_msg)
        self.img_pub.publish(to_image_msg(self.color, "bgr8", stamp))
        self.dbg_pub.publish(to_image_msg(self.debug, "bgr8", stamp))
        self.depth_pub.publish(to_image_msg(self.depth.astype(np.float32), "32FC1", stamp))
        self.marker_pub.publish(self.markers())

    def _marker(self, ns, mid, mtype):
        m = Marker()
        m.header.frame_id = self.frame
        m.ns, m.id, m.type, m.action = ns, mid, mtype, Marker.ADD
        m.pose.orientation.w = 1.0
        return m

    def markers(self):
        arr = MarkerArray()
        mid = 0
        for k, s in self.payload["sites"].items():
            x, y, z = s["position"]
            r, g, b = s["color"]
            sph = self._marker("sites", mid, Marker.SPHERE)
            sph.pose.position.x, sph.pose.position.y, sph.pose.position.z = x, y, z + 0.005
            sph.scale.x = sph.scale.y = sph.scale.z = 0.02
            sph.color.r, sph.color.g, sph.color.b, sph.color.a = r, g, b, 1.0
            arr.markers.append(sph)
            mid += 1

            arrow = self._marker("approach", mid, Marker.ARROW)
            arrow.points = [Point(x=x, y=y, z=z + 0.08), Point(x=x, y=y, z=z + 0.01)]
            arrow.scale.x, arrow.scale.y, arrow.scale.z = 0.004, 0.008, 0.01
            arrow.color.r, arrow.color.g, arrow.color.b, arrow.color.a = r, g, b, 0.8
            arr.markers.append(arrow)
            mid += 1

            txt = self._marker("labels", mid, Marker.TEXT_VIEW_FACING)
            txt.pose.position.x, txt.pose.position.y, txt.pose.position.z = x, y, z + 0.10
            txt.scale.z = 0.022
            txt.color.r = txt.color.g = txt.color.b = txt.color.a = 1.0
            err = s.get("error_mm")
            txt.text = rviz_text(s["label"] + (f" ({err:.1f} mm)" if err is not None and
                                               self.payload["source"] == "camera" else ""))
            arr.markers.append(txt)
            mid += 1

            # ground truth (simulation only): small white sphere
            tx, ty, tz = (float(v) for v in self.truth[k])
            gt = self._marker("ground_truth", mid, Marker.SPHERE)
            gt.pose.position.x, gt.pose.position.y, gt.pose.position.z = tx, ty, tz + 0.005
            gt.scale.x = gt.scale.y = gt.scale.z = 0.008
            gt.color.r = gt.color.g = gt.color.b = gt.color.a = 1.0
            arr.markers.append(gt)
            mid += 1

        cam = self._marker("camera", mid, Marker.CUBE)
        cam.pose.position.x, cam.pose.position.y, cam.pose.position.z = self.cam.position
        cam.scale.x, cam.scale.y, cam.scale.z = 0.09, 0.025, 0.025
        cam.color.r, cam.color.g, cam.color.b, cam.color.a = 0.15, 0.15, 0.15, 1.0
        arr.markers.append(cam)
        mid += 1
        fov = self._marker("camera", mid, Marker.LINE_LIST)
        cx, cy, cz = self.cam.position
        hw = self.cam.width / 2 / self.cam.fx * cz
        hh = self.cam.height / 2 / self.cam.fy * cz
        corners = [(cx - hw, cy - hh), (cx + hw, cy - hh), (cx + hw, cy + hh), (cx - hw, cy + hh)]
        for (qx, qy) in corners:
            fov.points += [Point(x=cx, y=cy, z=cz), Point(x=qx, y=qy, z=0.0)]
        fov.scale.x = 0.002
        fov.color.r = fov.color.g = fov.color.b = 0.6
        fov.color.a = 0.6
        arr.markers.append(fov)
        return arr


def main(args=None):
    rclpy.init(args=args)
    node = LandmarkNode()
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

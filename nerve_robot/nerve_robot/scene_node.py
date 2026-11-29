"""Examination scene node.

Adds the table and the patient's forearm and hand to MoveIt's planning scene
as collision objects, so motion planning avoids the patient. The arm comes from
the parametric forearm model (``arm_seed``, shared with the camera, the force
sensor and the acquisition), approximated by shapes kept slightly inside the
skin so the probe can still touch it.

It also publishes the examination room for RViz on /exam/patient_markers
(MarkerArray): table with legs, floor, chair, a seated patient whose
examined forearm is the same parametric model (skin mesh), the recording
electrodes with their leads, the amplifier head-box and the NCS machine on a
cart. The live part (probe on the robot, active site, CMAP on the machine's
screen) is published on the same topic by exam_live_viz. With
patient_collision:=true the patient's torso, head and upper arm are also added
to the planning scene, so MoveIt plans around the whole patient.

The target sites are published by landmark_node (camera).
"""

import math

import numpy as np
import os

import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Pose
from moveit_msgs.msg import CollisionObject, PlanningScene
from moveit_msgs.srv import ApplyPlanningScene
from geometry_msgs.msg import Point
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from shape_msgs.msg import SolidPrimitive
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray

from nerve_robot.exam_live import rviz_text
from nerve_robot.patient_model import (body_collision_shapes, chair_shapes, equipment_shapes,
                                       patient_shapes, room_shapes, skin_mesh, support_shapes)
from nerve_robot.vision import arm_from_seed, collision_primitives, yaw_quaternion


def make_pose(xyz, quat=(0.0, 0.0, 0.0, 1.0)):
    p = Pose()
    p.position.x, p.position.y, p.position.z = (float(v) for v in xyz)
    p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = (float(v) for v in quat)
    return p


def new_object(name, frame):
    obj = CollisionObject()
    obj.header.frame_id = frame
    obj.id = name
    obj.pose = make_pose((0, 0, 0))
    obj.operation = CollisionObject.ADD
    return obj


def add_box(obj, size, center, quat=(0.0, 0.0, 0.0, 1.0)):
    prim = SolidPrimitive()
    prim.type = SolidPrimitive.BOX
    prim.dimensions = [float(v) for v in size]
    obj.primitives.append(prim)
    obj.primitive_poses.append(make_pose(center, quat))


def cylinder_pose(start, end):
    """Centre, orientation and length of a cylinder whose axis goes from start to end."""
    sx, sy, sz = start
    ex, ey, ez = end
    dx, dy, dz = ex - sx, ey - sy, ez - sz
    length = math.sqrt(dx * dx + dy * dy + dz * dz)
    center = ((sx + ex) / 2, (sy + ey) / 2, (sz + ez) / 2)
    ux, uy, uz = dx / length, dy / length, dz / length
    axis = (-uy, ux, 0.0)                 # z x u
    s = math.sqrt(axis[0] ** 2 + axis[1] ** 2)
    if s < 1e-9:
        quat = (0.0, 0.0, 0.0, 1.0) if uz > 0 else (1.0, 0.0, 0.0, 0.0)
    else:
        angle = math.atan2(s, uz)
        k = math.sin(angle / 2) / s
        quat = (axis[0] * k, axis[1] * k, 0.0, math.cos(angle / 2))
    return center, quat, length


def add_cylinder(obj, start, end, radius):
    """Cylinder whose axis goes from `start` to `end`."""
    center, quat, length = cylinder_pose(start, end)
    prim = SolidPrimitive()
    prim.type = SolidPrimitive.CYLINDER
    prim.dimensions = [float(length), float(radius)]   # [height, radius]
    obj.primitives.append(prim)
    obj.primitive_poses.append(make_pose(center, quat))


def shape_marker(shape, frame, mid):
    """RViz marker for a box / ellipsoid / cylinder from patient_model."""
    m = Marker()
    m.header.frame_id = frame
    m.ns = "exam_room"
    m.id = mid
    m.action = Marker.ADD
    m.color = ColorRGBA(r=float(shape["color"][0]), g=float(shape["color"][1]),
                        b=float(shape["color"][2]), a=1.0)
    if shape["type"] == "line":
        m.type = Marker.LINE_STRIP
        m.pose = make_pose((0, 0, 0))
        m.scale.x = float(shape["width"])
        m.points = [Point(x=float(a), y=float(b), z=float(c)) for a, b, c in shape["points"]]
    elif shape["type"] == "text":
        m.type = Marker.TEXT_VIEW_FACING
        m.pose = make_pose(shape["position"])
        m.scale.z = float(shape["size"])
        m.text = rviz_text(shape["text"])
    elif shape["type"] == "cylinder":
        center, quat, length = cylinder_pose(shape["start"], shape["end"])
        m.type = Marker.CYLINDER
        m.pose = make_pose(center, quat)
        d = 2 * shape["radius"]
        m.scale.x, m.scale.y, m.scale.z = float(d), float(d), float(length)
    else:
        m.type = Marker.CUBE if shape["type"] == "box" else Marker.SPHERE
        m.pose = make_pose(shape["center"], yaw_quaternion(shape["yaw"]))
        m.scale.x, m.scale.y, m.scale.z = (float(v) for v in shape["size"])
    return m


class SceneNode(Node):
    def __init__(self):
        super().__init__("exam_scene")
        default_file = os.path.join(
            get_package_share_directory("nerve_robot"), "config", "exam_scene.yaml")
        self.declare_parameter("scene_file", default_file)
        self.declare_parameter("arm_seed", 0)
        self.declare_parameter("show_patient", True)        # RViz room + patient markers
        self.declare_parameter("patient_collision", False)  # body as MoveIt obstacles
        # "mesh": realistic MakeHuman patient posed on the arm model (meshes/patient/patient.dae)
        # "shapes": the simple patient made of primitives
        self.declare_parameter("patient_model", "mesh")
        # how the mesh patient is drawn: "dae" (textured model file) or "triangles" (coloured marker)
        self.declare_parameter("patient_render", "dae")
        self.declare_parameter("patient_dae", os.path.join(
            get_package_share_directory("nerve_robot"), "meshes", "patient", "patient.dae"))
        path = self.get_parameter("scene_file").value
        with open(path, "r") as f:
            self.cfg = yaml.safe_load(f)
        self.arm = arm_from_seed(int(self.get_parameter("arm_seed").value))
        self.get_logger().info(
            f"Scene from {path}, patient arm_seed {self.get_parameter('arm_seed').value}")

        self.patient_collision = bool(self.get_parameter("patient_collision").value)
        if bool(self.get_parameter("show_patient").value):
            latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.room_pub = self.create_publisher(MarkerArray, "/exam/patient_markers", latched)
            self.room = self.build_room_markers()
            self.publish_room()
            # republished every 2 s so RViz shows it even if the display is added later
            self.create_timer(2.0, self.publish_room)
            self.get_logger().info(
                f"Room and patient published on /exam/patient_markers ({len(self.room.markers)} markers)")

        self.client = self.create_client(ApplyPlanningScene, "/apply_planning_scene")
        self.applied = False
        self.timer = self.create_timer(1.0, self.try_apply)

    def build_objects(self):
        frame = self.cfg["frame_id"]
        table = new_object("table", frame)
        add_box(table, self.cfg["table"]["size"], self.cfg["table"]["center"])
        forearm = new_object("forearm", frame)
        hand = new_object("hand", frame)
        for p in collision_primitives(self.arm):
            if p["type"] == "cylinder":
                add_cylinder(forearm, p["start"], p["end"], p["radius"])
            else:
                add_box(hand, p["size"], p["center"], yaw_quaternion(p["yaw"]))
        objects = [table, forearm, hand]
        if self.patient_collision:
            body = new_object("patient_body", frame)
            pose = getattr(self, "patient_pose", None)
            if pose is not None:                     # realistic patient: shapes from its pose
                from nerve_robot.patient_mesh import body_collision_from_pose
                parts = body_collision_from_pose(pose)
            else:
                parts = body_collision_shapes(self.arm, self.cfg["table"])
            for p in parts:
                if p["type"] == "cylinder":
                    add_cylinder(body, p["start"], p["end"], p["radius"])
                elif p["type"] == "ellipsoid":
                    prim = SolidPrimitive()
                    prim.type = SolidPrimitive.SPHERE
                    prim.dimensions = [float(max(p["size"])) / 2]
                    body.primitives.append(prim)
                    body.primitive_poses.append(make_pose(p["center"]))
                else:
                    add_box(body, p["size"], p["center"], yaw_quaternion(p["yaw"]))
            objects.append(body)
        return objects

    def build_room_markers(self):
        frame = self.cfg["frame_id"]
        table = self.cfg["table"]
        arr = MarkerArray()
        mesh_markers = []
        shapes = None
        if self.get_parameter("patient_model").value == "mesh":
            try:
                shapes, mesh_markers = self.realistic_patient(frame)
            except Exception as e:  # noqa: BLE001  (never lose the scene because of the visual)
                self.get_logger().warn(f"Realistic patient unavailable ({e}); using the simple one")
        if shapes is None:
            shapes = (room_shapes(table) + patient_shapes(self.arm, table)
                      + equipment_shapes(self.arm, table))
            mesh_markers = [self.skin_marker(frame)]
        shapes = shapes + support_shapes(self.cfg)
        for i, sh in enumerate(shapes):
            arr.markers.append(shape_marker(sh, frame, i))
        for k, m in enumerate(mesh_markers):
            m.id = len(shapes) + k
            arr.markers.append(m)
        return arr

    def skin_marker(self, frame):
        skin = Marker()
        skin.header.frame_id = frame
        skin.ns = "exam_room"
        skin.type = Marker.TRIANGLE_LIST
        skin.action = Marker.ADD
        skin.pose = make_pose((0, 0, 0))
        skin.scale.x = skin.scale.y = skin.scale.z = 1.0
        skin.color = ColorRGBA(r=0.93, g=0.76, b=0.65, a=1.0)
        for tri in skin_mesh(self.arm):
            for v in tri:
                skin.points.append(Point(x=float(v[0]), y=float(v[1]), z=float(v[2])))
        return skin

    def realistic_patient(self, frame):
        """MakeHuman patient posed so its left forearm lies on the arm model."""
        from nerve_robot.patient_mesh import (PatientMesh, _ray_top, fit_to_arm, triangles,
                                              write_posed_dae)
        table = self.cfg["table"]
        pm = PatientMesh(self.get_parameter("patient_dae").value)
        pose = pm.solve_pose(self.arm, table)
        posed = fit_to_arm(pm, pm.skin(pose), self.arm)
        self.patient_pose = pose
        base = pm.meshes[0]
        skin_tris = posed[0][base["corner_v"][base["tris"]]]
        centres = skin_tris.mean(1)[:, :2]

        def skin_top(xa, ya):
            w = self.arm.arm_to_world(np.array(xa), np.array(ya), np.array(0.0))
            near = np.linalg.norm(centres - w[:2], axis=1) < 0.04
            top = _ray_top(skin_tris[near], w[:2]) if near.any() else None
            return 0.0 if top is None else top - self.arm.table_z

        shapes = (room_shapes(table) + chair_shapes(pose["hip_c"])
                  + equipment_shapes(self.arm, table, skin_top))
        m = Marker()
        m.header.frame_id = frame
        m.ns = "exam_room"
        m.action = Marker.ADD
        m.pose = make_pose((0, 0, 0))
        m.scale.x = m.scale.y = m.scale.z = 1.0
        if self.get_parameter("patient_render").value == "triangles":
            tris, cols = triangles(pm, posed)
            m.type = Marker.TRIANGLE_LIST
            m.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
            for tri, col in zip(tris, cols):
                for v, c in zip(tri, col):
                    m.points.append(Point(x=float(v[0]), y=float(v[1]), z=float(v[2])))
                    m.colors.append(ColorRGBA(r=float(c[0]), g=float(c[1]), b=float(c[2]), a=1.0))
        else:
            out_dir = os.path.join(os.path.expanduser("~"), ".ros", "nerve_patient")
            seed = int(self.get_parameter("arm_seed").value)
            path = write_posed_dae(pm, posed, out_dir, f"patient_arm{seed}.dae")
            m.type = Marker.MESH_RESOURCE
            m.mesh_resource = "file://" + path
            m.mesh_use_embedded_materials = True
            m.color = ColorRGBA(r=0.0, g=0.0, b=0.0, a=0.0)   # all zero: use the model's own materials
        self.get_logger().info(
            f"Realistic patient: leaning {pose['lean_deg']:.0f} deg, left forearm on the arm model "
            f"({self.get_parameter('patient_render').value})")
        return shapes, [m]

    def publish_room(self):
        now = self.get_clock().now().to_msg()
        for m in self.room.markers:
            m.header.stamp = now
        self.room_pub.publish(self.room)

    def try_apply(self):
        if self.applied:
            return
        if not self.client.service_is_ready():
            self.get_logger().info("Waiting for /apply_planning_scene (is move_group running?)")
            return
        scene = PlanningScene()
        scene.is_diff = True
        scene.world.collision_objects = self.build_objects()
        req = ApplyPlanningScene.Request()
        req.scene = scene
        self.applied = True            # avoid sending twice while waiting
        future = self.client.call_async(req)
        future.add_done_callback(self.on_applied)

    def on_applied(self, future):
        try:
            ok = future.result().success
        except Exception as e:  # noqa: BLE001
            ok = False
            self.get_logger().error(f"apply_planning_scene failed: {e}")
        if ok:
            self.get_logger().info("Table, forearm and hand added to the planning scene"
                                   + (" (+ patient body)" if self.patient_collision else ""))
            self.timer.cancel()
        else:
            self.get_logger().warn("Planning scene not applied, retrying")
            self.applied = False


def main(args=None):
    rclpy.init(args=args)
    node = SceneNode()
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

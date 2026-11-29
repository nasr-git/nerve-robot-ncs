"""Site motion node: robot side of the examination, under clinician control.

The node waits for commands on /exam/command (std_msgs/String):
  "start"    run the examination sequence
  "approve"  allow the stimulation the robot is waiting for
  "abort"    stop at once: cancel the current motion, lift the probe, go home

Target sites come from /exam/sites (published by landmark_node from the camera).

Sequence, for every site:
  1. plan and move (OMPL) to a pre-approach pose above the site, tool pointing down
  2. straight-line (Cartesian) move to just above the skin
  3. force-guided descent: 1 mm steps until the probe force reaches target_force
  4. at a stimulation site (wrist, elbow): wait for the clinician's approval
     while monitoring the force (no stimulation without approval)
  5. contact event -> recording electrode placed (apb) / stimulation (wrist, elbow);
     hold while monitoring the force, retreat at once above max_force (safety)
  6. straight-line retreat back up
Then return to the "ready" pose.

Without a GUI:  ros2 run nerve_robot site_motion --ros-args -p auto_start:=true -p require_approval:=false

Subscribes: /probe/wrench (geometry_msgs/WrenchStamped), /exam/command (std_msgs/String),
            /exam/sites (std_msgs/String, JSON, latched) target sites from the camera
Publishes:  /exam/status        (std_msgs/String)  human-readable progress
            /exam/state         (std_msgs/String, JSON {"state", "site", "message"})
                                state: idle | running | awaiting_approval | aborting | finished
            /exam/site_contact  (std_msgs/String, JSON {"site", "force"}) when contact is
                                reached (and approved): the acquisition node places the
                                recording electrode (apb) or stimulates (wrist, elbow)
"""

import json
import os
import threading
import time

import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Pose, WrenchStamped
from moveit_msgs.action import ExecuteTrajectory, MoveGroup
from moveit_msgs.msg import (BoundingVolume, Constraints, JointConstraint,
                             MotionPlanRequest, OrientationConstraint,
                             PositionConstraint)
from moveit_msgs.srv import GetCartesianPath
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from shape_msgs.msg import SolidPrimitive
from std_msgs.msg import String

SUCCESS = 1  # moveit_msgs/MoveItErrorCodes.SUCCESS

# Panda "ready" pose (same as the default pose in the demo)
READY_JOINTS = {
    "panda_joint1": 0.0,
    "panda_joint2": -0.785,
    "panda_joint3": 0.0,
    "panda_joint4": -2.356,
    "panda_joint5": 0.0,
    "panda_joint6": 1.571,
    "panda_joint7": 0.785,
}

# panda_link8 orientation with the tool pointing straight down
TOOL_DOWN = (1.0, 0.0, 0.0, 0.0)  # x, y, z, w

STIM_SITES = ("wrist", "elbow")


class Aborted(Exception):
    """Raised inside the sequence when the clinician presses Abort."""


def make_pose(xyz, quat=(0.0, 0.0, 0.0, 1.0)):
    p = Pose()
    p.position.x, p.position.y, p.position.z = (float(v) for v in xyz)
    p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = (float(v) for v in quat)
    return p


class SiteMotion(Node):
    def __init__(self):
        super().__init__("site_motion")
        default_file = os.path.join(
            get_package_share_directory("nerve_robot"), "config", "exam_scene.yaml")
        self.declare_parameter("scene_file", default_file)
        self.declare_parameter("sites", ["apb", "wrist", "elbow"])
        self.declare_parameter("group", "panda_arm")
        self.declare_parameter("ee_link", "panda_link8")
        self.declare_parameter("tcp_offset", 0.1034)      # link8 -> between the fingertips
        self.declare_parameter("approach_height", 0.10)   # pre-approach height above the site
        self.declare_parameter("probe_length", 0.025)     # spring-loaded probe below the TCP
        self.declare_parameter("search_margin", 0.010)    # start the force search 1 cm above skin
        self.declare_parameter("step", 0.001)             # descent step, m
        self.declare_parameter("max_search", 0.025)       # give up after this much travel
        self.declare_parameter("target_force", 2.0)       # N, good electrode contact
        self.declare_parameter("min_force", 0.5)          # N, below this contact is lost
        self.declare_parameter("max_force", 5.0)          # N, safety limit
        self.declare_parameter("dwell", 3.0)              # s, stimulation happens during the hold
        self.declare_parameter("velocity_scaling", 0.2)
        self.declare_parameter("cartesian_slowdown", 4.0)
        self.declare_parameter("auto_start", False)       # start without waiting for "start"
        self.declare_parameter("require_approval", True)  # clinician approves each stimulation
        self.declare_parameter("approval_timeout", 120.0) # s, then the site is skipped

        g = lambda n: self.get_parameter(n).value  # noqa: E731
        with open(g("scene_file"), "r") as f:
            self.cfg = yaml.safe_load(f)
        self.frame = self.cfg["frame_id"]
        self.site_names = list(g("sites"))
        self.group = g("group")
        self.ee = g("ee_link")
        self.tcp = float(g("tcp_offset"))
        self.h_app = float(g("approach_height"))
        self.probe = float(g("probe_length"))
        self.margin = float(g("search_margin"))
        self.step = float(g("step"))
        self.max_search = float(g("max_search"))
        self.f_target = float(g("target_force"))
        self.f_min = float(g("min_force"))
        self.f_max = float(g("max_force"))
        self.dwell = float(g("dwell"))
        self.vel = float(g("velocity_scaling"))
        self.slow = float(g("cartesian_slowdown"))
        self.auto_start = bool(g("auto_start"))
        self.require_approval = bool(g("require_approval"))
        self.approval_timeout = float(g("approval_timeout"))

        self.force = 0.0
        self.force_stamp = 0.0
        self.state = "idle"
        self.start_requested = False
        self.approved = False
        self.abort_requested = False
        self.active_handle = None      # goal handle of the motion in progress
        self.current_above = None      # pose above the site being worked on (for abort)
        self.state_site = None
        self.state_msg = ""

        self.status_pub = self.create_publisher(String, "/exam/status", 10)
        self.state_pub = self.create_publisher(String, "/exam/state", 10)
        self.contact_pub = self.create_publisher(String, "/exam/site_contact", 10)
        self.move_client = ActionClient(self, MoveGroup, "/move_action")
        self.exec_client = ActionClient(self, ExecuteTrajectory, "/execute_trajectory")
        self.cart_client = self.create_client(GetCartesianPath, "/compute_cartesian_path")
        self.create_subscription(WrenchStamped, "/probe/wrench", self.on_wrench, 10)
        self.create_subscription(String, "/exam/command", self.on_command, 10)
        self.sites = None
        self.sites_source = None
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(String, "/exam/sites", self.on_sites, latched)
        # re-publish the state regularly so a GUI started later is up to date
        self.create_timer(1.0, self.publish_state)

    # ------------------------------------------------------------ inputs
    def on_wrench(self, msg):
        self.force = msg.wrench.force.z
        self.force_stamp = time.time()

    def on_sites(self, msg):
        d = json.loads(msg.data)
        if self.sites is None:
            self.get_logger().info(f"Received {len(d['sites'])} target sites (source: {d['source']})")
        self.sites = d["sites"]
        self.sites_source = d["source"]

    def on_command(self, msg):
        cmd = msg.data.strip().lower()
        if cmd == "start":
            if self.state in ("idle", "finished"):
                self.start_requested = True
            else:
                self.get_logger().warn(f"'start' ignored: exam already {self.state}")
        elif cmd == "approve":
            if self.state == "awaiting_approval":
                self.approved = True
            else:
                self.get_logger().warn("'approve' ignored: no stimulation is waiting")
        elif cmd == "abort":
            if self.state in ("running", "awaiting_approval"):
                self.get_logger().warn("ABORT requested")
                self.abort_requested = True
                handle = self.active_handle
                if handle is not None:
                    handle.cancel_goal_async()
        else:
            self.get_logger().warn(f"Unknown command '{cmd}' (start / approve / abort)")

    # ------------------------------------------------------------ outputs
    def status(self, text):
        self.get_logger().info(text)
        self.status_pub.publish(String(data=text))

    def set_state(self, state, site=None, message=""):
        self.state, self.state_site, self.state_msg = state, site, message
        self.publish_state()

    def publish_state(self):
        self.state_pub.publish(String(data=json.dumps(
            {"state": self.state, "site": self.state_site, "message": self.state_msg,
             "require_approval": self.require_approval})))

    # ------------------------------------------------------------ waiting helpers
    def check_abort(self):
        if self.abort_requested:
            raise Aborted()

    def sleep(self, seconds):
        t_end = time.time() + seconds
        while time.time() < t_end:
            self.check_abort()
            time.sleep(min(0.02, max(t_end - time.time(), 0.0)))

    def wait(self, future, timeout=60.0):
        t0 = time.time()
        while not future.done():
            self.check_abort()
            if time.time() - t0 > timeout:
                return None
            time.sleep(0.02)
        return future.result()

    def read_force(self, settle=0.15):
        """Let the arm settle, then return the latest force (None if no sensor)."""
        self.sleep(settle)
        if time.time() - self.force_stamp > 1.0:
            return None
        return self.force

    # ------------------------------------------------------------ motions
    def base_request(self):
        req = MotionPlanRequest()
        req.group_name = self.group
        req.num_planning_attempts = 10
        req.allowed_planning_time = 5.0
        req.max_velocity_scaling_factor = self.vel
        req.max_acceleration_scaling_factor = self.vel
        req.start_state.is_diff = True
        ws = req.workspace_parameters
        ws.header.frame_id = self.frame
        ws.min_corner.x, ws.min_corner.y, ws.min_corner.z = -1.0, -1.0, -0.1
        ws.max_corner.x, ws.max_corner.y, ws.max_corner.z = 1.0, 1.0, 1.5
        return req

    def run_goal(self, client, goal, what, timeout=60.0):
        handle = self.wait(client.send_goal_async(goal), 10.0)
        if handle is None or not handle.accepted:
            self.get_logger().error(f"{what}: goal rejected")
            return None
        self.active_handle = handle
        try:
            res = self.wait(handle.get_result_async(), timeout)
        finally:
            self.active_handle = None
        if res is None:
            self.get_logger().error(f"{what}: timed out")
        return res

    def send_move_group(self, req, what):
        goal = MoveGroup.Goal()
        goal.request = req
        goal.planning_options.plan_only = False
        goal.planning_options.replan = True
        goal.planning_options.replan_attempts = 3
        res = self.run_goal(self.move_client, goal, what)
        self.check_abort()             # a cancelled goal is an abort, not a failure
        if res is None:
            return False
        code = res.result.error_code.val
        if code != SUCCESS:
            self.get_logger().error(f"{what}: failed (MoveIt error code {code})")
            return False
        return True

    def move_to_pose(self, xyz, quat, what):
        req = self.base_request()
        pc = PositionConstraint()
        pc.header.frame_id = self.frame
        pc.link_name = self.ee
        region = BoundingVolume()
        region.primitives.append(SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[0.002]))
        region.primitive_poses.append(make_pose(xyz))
        pc.constraint_region = region
        pc.weight = 1.0

        oc = OrientationConstraint()
        oc.header.frame_id = self.frame
        oc.link_name = self.ee
        oc.orientation = make_pose((0, 0, 0), quat).orientation
        oc.absolute_x_axis_tolerance = 0.01
        oc.absolute_y_axis_tolerance = 0.01
        oc.absolute_z_axis_tolerance = 0.01
        oc.weight = 1.0

        c = Constraints()
        c.position_constraints.append(pc)
        c.orientation_constraints.append(oc)
        req.goal_constraints.append(c)
        return self.send_move_group(req, what)

    def move_to_ready(self):
        req = self.base_request()
        c = Constraints()
        for name, pos in READY_JOINTS.items():
            jc = JointConstraint()
            jc.joint_name = name
            jc.position = pos
            jc.tolerance_above = jc.tolerance_below = 0.01
            jc.weight = 1.0
            c.joint_constraints.append(jc)
        req.goal_constraints.append(c)
        return self.send_move_group(req, "ready pose")

    @staticmethod
    def slow_down(traj, f):
        """compute_cartesian_path (Humble) has no speed setting: stretch time."""
        for pt in traj.joint_trajectory.points:
            t = (pt.time_from_start.sec + pt.time_from_start.nanosec * 1e-9) * f
            pt.time_from_start.sec = int(t)
            pt.time_from_start.nanosec = int((t - int(t)) * 1e9)
            pt.velocities = [v / f for v in pt.velocities]
            pt.accelerations = [a / (f * f) for a in pt.accelerations]
        return traj

    def move_straight(self, xyz, quat, what, slowdown=None):
        req = GetCartesianPath.Request()
        req.header.frame_id = self.frame
        req.header.stamp = self.get_clock().now().to_msg()
        req.start_state.is_diff = True
        req.group_name = self.group
        req.link_name = self.ee
        req.waypoints = [make_pose(xyz, quat)]
        req.max_step = 0.005
        req.jump_threshold = 0.0
        req.avoid_collisions = True
        res = self.wait(self.cart_client.call_async(req), 10.0)
        if res is None:
            self.get_logger().error(f"{what}: Cartesian service timed out")
            return False
        if res.fraction < 0.99:
            self.get_logger().error(
                f"{what}: only {res.fraction * 100:.0f}% of the straight path is feasible")
            return False
        goal = ExecuteTrajectory.Goal()
        goal.trajectory = self.slow_down(res.solution, slowdown or self.slow)
        out = self.run_goal(self.exec_client, goal, what)
        self.check_abort()
        if out is None or out.result.error_code.val != SUCCESS:
            self.get_logger().error(f"{what}: execution failed")
            return False
        return True

    # ------------------------------------------------------------ sequence
    def wait_for_moveit(self):
        self.status("Waiting for MoveIt (move_action, execute_trajectory, compute_cartesian_path)...")
        ok = (self.move_client.wait_for_server(timeout_sec=30.0)
              and self.exec_client.wait_for_server(timeout_sec=30.0)
              and self.cart_client.wait_for_service(timeout_sec=30.0))
        if not ok:
            self.status("ERROR: MoveIt interfaces not available. Is the exam_scene launch running?")
        return ok

    def wait_for_approval(self, name, label):
        """Hold contact until the clinician approves. Returns True if approved."""
        self.approved = False
        self.set_state("awaiting_approval", name, f"Approve stimulation at {label}?")
        self.status(f"[{label}] waiting for clinician approval to stimulate")
        t0 = time.time()
        warned = False
        while not self.approved:
            f = self.read_force(settle=0.1) or 0.0
            if f > self.f_max:
                self.status(f"[{label}] SAFETY: force {f:.2f} N > {self.f_max:.1f} N while waiting")
                self.set_state("running", name)
                return False
            if f < self.f_min and not warned:
                self.status(f"[{label}] WARNING: contact lost while waiting ({f:.2f} N)")
                warned = True
            if time.time() - t0 > self.approval_timeout:
                self.status(f"[{label}] no approval within {self.approval_timeout:.0f} s, skipping site")
                self.set_state("running", name)
                return False
        self.set_state("running", name)
        self.status(f"[{label}] stimulation approved by clinician")
        return True

    def visit(self, name):
        site = self.sites[name]
        label = site.get("label", name)
        x, y, z = site["position"]
        above = (x, y, z + self.tcp + self.h_app)
        self.current_above = above
        # TCP height at which the probe tip is search_margin above the skin
        z_start = z + self.tcp + self.probe + self.margin
        self.set_state("running", name)

        self.status(f"[{label}] moving above the site")
        if not self.move_to_pose(above, TOOL_DOWN, f"{name} pre-approach"):
            return False
        self.status(f"[{label}] straight approach")
        if not self.move_straight((x, y, z_start), TOOL_DOWN, f"{name} approach"):
            return False

        # ---- force-guided descent
        if self.read_force() is None:
            self.status(f"[{label}] no force signal on /probe/wrench, is contact_sensor_sim running?")
            self.move_straight(above, TOOL_DOWN, f"{name} retreat")
            return False
        self.status(f"[{label}] force-guided descent (target {self.f_target:.1f} N)")
        z_cmd, travelled, f = z_start, 0.0, 0.0
        while travelled < self.max_search:
            f = self.read_force() or 0.0
            if f >= self.f_target:
                break
            step = self.step / 2 if f >= self.f_min else self.step   # finer once touching
            z_cmd -= step
            travelled += step
            if not self.move_straight((x, y, z_cmd), TOOL_DOWN, f"{name} step", slowdown=1.0):
                break
        f = self.read_force() or 0.0
        if f < self.f_target * 0.75:
            self.status(f"[{label}] NO CONTACT after {travelled * 1000:.0f} mm (force {f:.2f} N)")
            self.move_straight(above, TOOL_DOWN, f"{name} retreat")
            return False
        self.status(f"[{label}] CONTACT: {f:.2f} N after {travelled * 1000:.0f} mm")

        # ---- clinician approval before any stimulation
        approved = True
        if name in STIM_SITES and self.require_approval:
            approved = self.wait_for_approval(name, label)
        if approved:
            f = self.read_force(settle=0.05) or f
            self.contact_pub.publish(String(data=json.dumps({"site": name, "force": round(f, 3)})))

        # ---- hold, monitoring the force
        t0, samples, safe = time.time(), [], approved
        while approved and time.time() - t0 < self.dwell:
            f = self.read_force(settle=0.05) or 0.0
            samples.append(f)
            if f > self.f_max:
                self.status(f"[{label}] SAFETY: force {f:.2f} N > {self.f_max:.1f} N, retreating")
                safe = False
                break
        if samples:
            mean = sum(samples) / len(samples)
            lost = sum(1 for v in samples if v < self.f_min)
            self.status(f"[{label}] hold done: mean {mean:.2f} N, "
                        f"min {min(samples):.2f} N, max {max(samples):.2f} N, "
                        f"{lost} samples below {self.f_min:.1f} N")

        self.status(f"[{label}] retreating")
        if not self.move_straight(above, TOOL_DOWN, f"{name} retreat"):
            return False
        return safe

    def run_sequence(self):
        if self.sites is None:
            self.status("No target sites yet (is landmark_node running?). Exam not started.")
            self.set_state("idle", None, "no target sites from the camera")
            return
        self.set_state("running", None, "exam in progress")
        self.status(f"=== Examination started (sites from {self.sites_source}) ===")
        done = []
        try:
            self.move_to_ready()
            for name in self.site_names:
                if name not in self.sites:
                    self.status(f"Unknown site '{name}', skipping")
                    continue
                if self.visit(name):
                    done.append(name)
                else:
                    self.status(f"[{name}] FAILED, going back to ready pose")
                    self.move_to_ready()
            self.current_above = None
            self.status("Returning to ready pose")
            self.move_to_ready()
            msg = f"{len(done)}/{len(self.site_names)} sites done ({', '.join(done)})"
            self.status(f"=== Examination finished: {msg} ===")
            self.set_state("finished", None, msg)
        except Aborted:
            self.safe_stop()

    def safe_stop(self):
        """After Abort: lift the probe straight up, then go to the ready pose."""
        self.set_state("aborting", None, "aborting: lifting probe and going home")
        self.status("!!! ABORTED by clinician: lifting the probe and returning home")
        self.abort_requested = False
        try:
            if self.current_above is not None:
                self.move_straight(self.current_above, TOOL_DOWN, "abort retreat")
            self.move_to_ready()
        except Aborted:
            self.status("Second abort: robot stopped where it is")
        self.abort_requested = False
        self.current_above = None
        self.set_state("idle", None, "exam aborted")
        self.status("Robot safe. Ready for a new exam.")

    def spin_loop(self):
        if not self.wait_for_moveit():
            return
        self.set_state("idle", None, "ready")
        if self.auto_start:
            self.start_requested = True
        else:
            self.status("Ready. Waiting for 'start' on /exam/command (GUI Start button).")
        while rclpy.ok():
            if self.start_requested:
                self.start_requested = False
                self.abort_requested = False
                self.run_sequence()
                if self.auto_start:
                    return
            time.sleep(0.05)


def main(args=None):
    rclpy.init(args=args)
    node = SiteMotion()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()
    try:
        node.spin_loop()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

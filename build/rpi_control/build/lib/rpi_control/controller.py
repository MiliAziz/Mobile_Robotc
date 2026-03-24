import math
import os
import csv
import subprocess
from datetime import datetime
from enum import Enum

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist, PointStamped
from sensor_msgs.msg import LaserScan
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy

import matplotlib
matplotlib.use("Agg")  # headless-safe (works on RPi without display)
import matplotlib.pyplot as plt


class Mode(Enum):
    SEARCH = 0
    APPROACH_VISION = 1
    APPROACH_LIDAR = 2
    STOP = 3
    PICKUP = 4  # NEW


class BottleControllerLidar(Node):
    def __init__(self):
        super().__init__("bottle_controller_lidar")

        # Topics
        self.declare_parameter("center_topic", "/bottle_center")
        self.declare_parameter("scan_topic", "/bottle_scan")
        self.declare_parameter("cmd_vel_topic", "/cmd_vel")

        # Control params (vision)
        self.declare_parameter("kx", 1.0)        # steering gain
        self.declare_parameter("max_w", 1.0)     # rad/s clamp
        self.declare_parameter("search_w", 0.5)  # rad/s

        # Motion params
        self.declare_parameter("v_forward", 0.10)     # m/s (vision mode)
        self.declare_parameter("v_lidar", 0.08)       # m/s (lidar fallback mode)
        self.declare_parameter("v_min", 0.03)         # m/s minimum creep when close
        self.declare_parameter("slow_dist", 0.3)     # start slowing down under this distance (m)
        self.declare_parameter("stop_dist", 0.165)     # STOP under this distance (m)

        # Detection filtering
        self.declare_parameter("min_conf", 0.35)
        self.declare_parameter("lost_timeout", 0.25)  # seconds until we consider vision lost
        self.declare_parameter("control_hz", 20.0)

        # Logging / plotting
        self.declare_parameter("log_dir", "/tmp/bottle_logs")
        self.declare_parameter("save_plot_on_stop", True)

        self.center_topic = self.get_parameter("center_topic").value
        self.scan_topic = self.get_parameter("scan_topic").value
        self.cmd_vel_topic = self.get_parameter("cmd_vel_topic").value

        self.kx = float(self.get_parameter("kx").value)
        self.max_w = float(self.get_parameter("max_w").value)
        self.search_w = float(self.get_parameter("search_w").value)

        self.v_forward = float(self.get_parameter("v_forward").value)
        self.v_lidar = float(self.get_parameter("v_lidar").value)
        self.v_min = float(self.get_parameter("v_min").value)
        self.slow_dist = float(self.get_parameter("slow_dist").value)
        self.stop_dist = float(self.get_parameter("stop_dist").value)

        self.min_conf = float(self.get_parameter("min_conf").value)
        self.lost_timeout = float(self.get_parameter("lost_timeout").value)
        self.control_hz = float(self.get_parameter("control_hz").value)

        self.log_dir = str(self.get_parameter("log_dir").value)
        self.save_plot_on_stop = bool(self.get_parameter("save_plot_on_stop").value)
        os.makedirs(self.log_dir, exist_ok=True)

        sensor_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10
        )

        # Subs / pubs
        self.sub_center = self.create_subscription(
            PointStamped, self.center_topic, self.cb_center, sensor_qos
        )
        self.sub_scan = self.create_subscription(
            LaserScan, self.scan_topic, self.cb_scan, sensor_qos
        )
        self.pub_cmd = self.create_publisher(Twist, self.cmd_vel_topic, 10)

        # State
        self.mode = Mode.SEARCH
        self.ex = 0.0
        self.ex_last = 0.0
        self.last_seen_time = None

        self.d_min = float("inf")
        self.last_scan_time = None

        # Logging buffers (ONLY from first detection -> STOP)
        self.logging_active = False
        self.t0 = None
        self.log_t = []
        self.log_e_ang = []    # angular error (ex)
        self.log_e_trans = []  # translation error (d_min - stop_dist)
        self.logged_once = False

        # NEW: pickup execution (run once)
        self.pickup_executed = False
        self.rpi_ip = "172.20.10.11"

        self.timer = self.create_timer(1.0 / self.control_hz, self.step)

        self.get_logger().info(
            f"Controller: vision={self.center_topic} scan={self.scan_topic} cmd={self.cmd_vel_topic}"
        )
        self.get_logger().info(
            f"Logging: dir={self.log_dir} save_plot_on_stop={self.save_plot_on_stop}"
        )

    # -------------------------
    # Callbacks
    # -------------------------
    def cb_center(self, msg: PointStamped):
        conf = float(msg.point.z)
        if conf < self.min_conf:
            return

        # Start logging exactly when we FIRST locate the bottle (leave SEARCH)
        if self.mode == Mode.SEARCH and not self.logging_active:
            self.start_logging()

        self.ex = float(msg.point.x)
        self.ex_last = self.ex
        self.last_seen_time = self.get_clock().now()

        if self.mode not in (Mode.STOP, Mode.PICKUP):
            self.mode = Mode.APPROACH_VISION

    def cb_scan(self, msg: LaserScan):
        valid = []
        for r in msg.ranges:
            if math.isfinite(r) and msg.range_min <= r <= msg.range_max:
                valid.append(r)
        self.d_min = min(valid) if valid else float("inf")
        self.last_scan_time = self.get_clock().now()

    # -------------------------
    # Helpers
    # -------------------------
    def start_logging(self):
        self.logging_active = True
        self.logged_once = False
        self.t0 = self.get_clock().now()
        self.log_t.clear()
        self.log_e_ang.clear()
        self.log_e_trans.clear()
        self.get_logger().info("Bottle located -> START logging errors (approach phase).")

    def age_since_seen(self) -> float:
        if self.last_seen_time is None:
            return float("inf")
        now = self.get_clock().now()
        return (now - self.last_seen_time).nanoseconds * 1e-9

    def clamp(self, x, lo, hi):
        return max(lo, min(hi, x))

    def publish_cmd(self, v, w):
        cmd = Twist()
        cmd.linear.x = float(v)
        cmd.angular.z = float(w)
        self.pub_cmd.publish(cmd)

    def v_from_distance(self, d: float, v_nom: float) -> float:
        """
        Simple slowdown ramp:
        - if d <= stop_dist -> 0
        - if stop_dist < d < slow_dist -> interpolate between v_min and v_nom
        - if d >= slow_dist -> v_nom
        """
        if not math.isfinite(d):
            return 0.0
        if d <= self.stop_dist:
            return 0.0
        if d >= self.slow_dist:
            return v_nom

        ratio = (d - self.stop_dist) / (self.slow_dist - self.stop_dist)  # 0..1
        return self.v_min + ratio * (v_nom - self.v_min)

    def log_sample_if_needed(self):
        if not self.logging_active or self.t0 is None:
            return

        now = self.get_clock().now()
        t = (now - self.t0).nanoseconds * 1e-9

        e_ang = float(self.ex)  # angular feature error
        d = float(self.d_min)
        e_trans = float("nan") if not math.isfinite(d) else (d - self.stop_dist)

        self.log_t.append(t)
        self.log_e_ang.append(e_ang)
        self.log_e_trans.append(e_trans)

    def save_logs(self):
        if self.logged_once:
            return
        self.logged_once = True

        if len(self.log_t) < 2:
            self.get_logger().warn("Not enough samples to save logs.")
            return

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = os.path.join(self.log_dir, f"approach_errors_{stamp}.csv")
        ang_png_path = os.path.join(self.log_dir, f"approach_errors_{stamp}_angular.png")
        trans_png_path = os.path.join(self.log_dir, f"approach_errors_{stamp}_translation.png")

        # CSV
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t_s", "e_ang_ex", "e_trans_m", "d_min_m", "stop_dist_m"])
            for t, ea, et in zip(self.log_t, self.log_e_ang, self.log_e_trans):
                dmin = float("nan") if not math.isfinite(self.d_min) else float(self.d_min)
                w.writerow([t, ea, et, dmin, self.stop_dist])

        self.get_logger().info(f"Saved CSV: {csv_path}")

        if not self.save_plot_on_stop:
            return

        # Angular plot
        plt.figure()
        plt.plot(self.log_t, self.log_e_ang)
        plt.xlabel("Time (s)")
        plt.ylabel("Angular error ex")
        plt.title("Angular error during approach")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(ang_png_path, dpi=200)
        plt.close()

        # Translation plot
        plt.figure()
        plt.plot(self.log_t, self.log_e_trans)
        plt.xlabel("Time (s)")
        plt.ylabel("Translation error (m) = d_min - stop_dist")
        plt.title("Translation error during approach")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(trans_png_path, dpi=200)
        plt.close()

        self.get_logger().info(f"Saved plots: {ang_png_path} | {trans_png_path}")

    # -------------------------
    # Control loop
    # -------------------------
    def step(self):
        # If we're within stop distance -> transition to PICKUP (instead of STOP)
        if math.isfinite(self.d_min) and self.d_min <= self.stop_dist:
            self.mode = Mode.PICKUP

        # NEW: PICKUP state runs the remote script once, then goes to STOP
        if self.mode == Mode.PICKUP:
            self.publish_cmd(0.0, 0.0)

            if not self.pickup_executed:
                self.get_logger().info("PICKUP reached -> running /home/slam/test_sequence.py via SSH...")

                try:
                    cmd = f'ssh slam@{self.rpi_ip} "/home/slam/test_sequence.py"'
                    subprocess.run(cmd, shell=True, check=True)
                    self.get_logger().info("Pickup sequence completed successfully.")
                except Exception as e:
                    self.get_logger().error(f"Pickup sequence failed: {e}")

                self.pickup_executed = True
                self.mode = Mode.STOP

            return

        # STOP state: stay stopped + save logs once
        if self.mode == Mode.STOP:
            self.publish_cmd(0.0, 0.0)
            if self.logging_active:
                self.logging_active = False
                self.get_logger().info("STOP reached -> saving error logs/plots.")
                self.save_logs()
            return

        if self.mode == Mode.SEARCH:
            # Rotate until bottle detected (cb_center switches to APPROACH_VISION)
            self.publish_cmd(0.0, self.search_w)
            return

        # Log ONLY during approach (from first detection until PICKUP/STOP)
        if self.mode in (Mode.APPROACH_VISION, Mode.APPROACH_LIDAR):
            self.log_sample_if_needed()

        # Vision lost? -> go to lidar fallback
        if self.mode == Mode.APPROACH_VISION and self.age_since_seen() > self.lost_timeout:
            self.mode = Mode.APPROACH_LIDAR

        if self.mode == Mode.APPROACH_VISION:
            w = -self.kx * self.ex
            w = self.clamp(w, -self.max_w, self.max_w)

            v = self.v_from_distance(self.d_min, self.v_forward)  # safer than bbox size
            self.publish_cmd(v, w)
            return

        if self.mode == Mode.APPROACH_LIDAR:
            # In lidar fallback: go straight (since your /bottle_scan is aligned with camera direction)
            v = self.v_from_distance(self.d_min, self.v_lidar)
            self.publish_cmd(v, 0.0)
            return


def main(args=None):
    rclpy.init(args=args)
    node = BottleControllerLidar()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.publish_cmd(0.0, 0.0)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
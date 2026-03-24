import math

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan

from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy


class LidarReader(Node):
    def __init__(self):
        super().__init__("lidar_reader")

        # Params
        self.declare_parameter("scan_topic", "/scan")
        self.declare_parameter("out_topic", "/bottle_scan")
        self.declare_parameter("center_angle_deg", 90.0)  # +Y axis in LaserScan convention
        self.declare_parameter("window_deg", 30.0)        # total window width (e.g. 30° => ±15°)

        self.scan_topic = self.get_parameter("scan_topic").value
        self.out_topic = self.get_parameter("out_topic").value
        self.center_angle_deg = float(self.get_parameter("center_angle_deg").value)
        self.window_deg = float(self.get_parameter("window_deg").value)

        # QoS: match common /scan publishers (BEST_EFFORT)
        qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10
        )

        self.pub = self.create_publisher(LaserScan, self.out_topic, qos)
        self.sub = self.create_subscription(LaserScan, self.scan_topic, self.cb, qos)

        self.get_logger().info(
            f"Sub: {self.scan_topic}  -> Pub: {self.out_topic}  "
            f"center={self.center_angle_deg}deg window={self.window_deg}deg"
        )

    @staticmethod
    def _clamp(v: int, lo: int, hi: int) -> int:
        return max(lo, min(hi, v))

    def cb(self, msg: LaserScan):
        n = len(msg.ranges)
        if n == 0:
            return

        center = math.radians(self.center_angle_deg)
        half = math.radians(self.window_deg) * 0.5

        a0 = center - half
        a1 = center + half

        angle_min = msg.angle_min
        angle_inc = msg.angle_increment

        def angle_to_index(a_rad: float) -> int:
            return int(round((a_rad - angle_min) / angle_inc))

        i0 = self._clamp(angle_to_index(a0), 0, n - 1)
        i1 = self._clamp(angle_to_index(a1), 0, n - 1)

        # Ensure ordering
        if i0 > i1:
            i0, i1 = i1, i0

        new_msg = LaserScan()
        new_msg.header = msg.header  # keep same timestamp + frame_id (scan frame)
        new_msg.angle_min = angle_min + i0 * angle_inc
        new_msg.angle_max = angle_min + i1 * angle_inc
        new_msg.angle_increment = msg.angle_increment
        new_msg.time_increment = msg.time_increment
        new_msg.scan_time = msg.scan_time
        new_msg.range_min = msg.range_min
        new_msg.range_max = msg.range_max

        # Slice ranges/intensities
        new_msg.ranges = list(msg.ranges[i0:i1 + 1])
        if len(msg.intensities) == n:
            new_msg.intensities = list(msg.intensities[i0:i1 + 1])
        else:
            new_msg.intensities = []

        self.pub.publish(new_msg)


def main(args=None):
    rclpy.init(args=args)
    node = LidarReader()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
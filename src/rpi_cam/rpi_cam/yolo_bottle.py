import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage

import numpy as np
import cv2
import time
import torch
from ultralytics import YOLO

from geometry_msgs.msg import PointStamped
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy

class YOLOBottle(Node):
    def __init__(self):
        super().__init__("yolo_bottle")

        self.declare_parameter("image_topic", "/out/compressed")
        self.declare_parameter("model", "/home/aziz/projet3a_ws/src/rpi_cam/resource/yolo11n.pt")   # or "/path/to/best.pt"
        self.declare_parameter("conf", 0.6)
        self.declare_parameter("target_class", "bottle")  # name to filter
        self.declare_parameter("show_window", True)
        self.declare_parameter("window_name", "YOLO11 Bottle")

        self.image_topic = self.get_parameter("image_topic").value
        self.model_path = self.get_parameter("model").value
        self.conf = float(self.get_parameter("conf").value)
        self.target_class = self.get_parameter("target_class").value
        self.show_window = bool(self.get_parameter("show_window").value)
        self.window_name = self.get_parameter("window_name").value

        # Device
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # Load YOLO
        self.model = YOLO(self.model_path)
        try:
            self.model.fuse()
        except Exception:
            pass
        self.model.to(self.device)
        self.names = self.model.names  # id -> name mapping

        # FPS (smooth)
        self.prev_time = time.time()
        self.fps = 0.0
        self.alpha = 0.9

        self.sub = self.create_subscription(
            CompressedImage, self.image_topic, self.cb, 10
        )

        self.get_logger().info(
            f"YOLO model={self.model_path} device={self.device} topic={self.image_topic} "
            f"filter={self.target_class}"
        )
        self.declare_parameter("center_topic", "/bottle_center")
        self.center_topic = self.get_parameter("center_topic").value

        sensor_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=5
        )
        self.center_pub = self.create_publisher(PointStamped, self.center_topic, sensor_qos)

    def cb(self, msg: CompressedImage):
        # Decode compressed image
        np_arr = np.frombuffer(msg.data, dtype=np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if frame is None:
            return

        # YOLO inference
        results = self.model.predict(source=frame, conf=self.conf, verbose=False)[0]

        overlay = frame.copy()

        # Draw only bottles
        best = None  # (conf, x1, y1, x2, y2)

        if results.boxes is not None:
            for b in results.boxes:
                cls_id = int(b.cls[0])
                cls_name = self.names.get(cls_id, str(cls_id))
                if self.target_class and cls_name != self.target_class:
                    continue

                score = float(b.conf[0])
                x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())

                if best is None or score > best[0]:
                    best = (score, x1, y1, x2, y2)

        # If we found a bottle: publish its center error
        h, w = frame.shape[:2]
        if best is not None:
            score, x1, y1, x2, y2 = best
            cx = 0.5 * (x1 + x2)

            # normalized error in [-1, 1]
            e_x = (cx - (w / 2.0)) / (w / 2.0)

            msg_out = PointStamped()
            msg_out.header = msg.header  # keep same stamp/frame
            msg_out.point.x = float(e_x)
            msg_out.point.y = 0.0
            msg_out.point.z = float(score)
            self.center_pub.publish(msg_out)

            # draw
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(overlay, f"bottle {score:.2f} ex={e_x:.2f}",
                        (x1, max(0, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # FPS
        now = time.time()
        dt = now - self.prev_time
        self.prev_time = now
        if dt > 0:
            inst = 1.0 / dt
            self.fps = self.alpha * self.fps + (1 - self.alpha) * inst

        cv2.putText(
            overlay, f"FPS: {self.fps:.2f}",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
        )

        if self.show_window:
            cv2.imshow(self.window_name, overlay)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                cv2.destroyAllWindows()
                rclpy.shutdown()


def main(args=None):
    rclpy.init(args=args)
    node = YOLOBottle()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
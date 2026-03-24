import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage

import numpy as np
import cv2
import time


class ImageViewer(Node):

    def __init__(self):
        super().__init__("image_viewer")

        self.declare_parameter("image_topic", "/out/compressed")

        self.image_topic = self.get_parameter(
            "image_topic"
        ).get_parameter_value().string_value

        self.sub = self.create_subscription(
            CompressedImage,
            self.image_topic,
            self.cb,
            10
        )

        # FPS variables
        self.prev_time = time.time()
        self.fps = 0.0
        self.alpha = 0.9  # smoothing factor (0.9 = smooth)

        self.get_logger().info(f"Subscribed to: {self.image_topic}")
        self.get_logger().info("Press 'q' to quit.")

    def cb(self, msg: CompressedImage):

        # --- Decode compressed image ---
        np_arr = np.frombuffer(msg.data, dtype=np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if frame is None:
            return

        # --- FPS computation ---
        current_time = time.time()
        dt = current_time - self.prev_time
        self.prev_time = current_time

        if dt > 0:
            instant_fps = 1.0 / dt
            # Exponential smoothing
            self.fps = self.alpha * self.fps + (1 - self.alpha) * instant_fps

        # --- Draw FPS on image ---
        cv2.putText(
            frame,
            f"FPS: {self.fps:.2f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
            cv2.LINE_AA
        )

        # --- Show image ---
        cv2.imshow("RPi Camera", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            cv2.destroyAllWindows()
            rclpy.shutdown()


def main(args=None):
    rclpy.init(args=args)
    node = ImageViewer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
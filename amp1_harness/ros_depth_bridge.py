"""Standalone lightweight ROS2 -> HTTP 16-bit Depth Bridge to run on Quanta X1 Pro (10.230.24.19).

Run inside the robot ROS2 environment:
  # 1. Discover available depth & camera_info topics:
  python3 ros_depth_bridge.py --list-topics

  # 2. Start HTTP bridge (example topics; replace with actual topic names from step 1):
  python3 ros_depth_bridge.py \
    --port 8090 \
    --front-depth /camera_front/aligned_depth_to_color/image_raw \
    --front-info  /camera_front/aligned_depth_to_color/camera_info

Then start `amp1_harness` on your laptop with:
  python -m amp1_harness.cli --demo D3 --depth-source ros-http --depth-url http://10.230.24.19:8090
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import threading
import time
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image


def _decode_depth_to_mm(msg: Any) -> np.ndarray:
    """Convert ROS2 sensor_msgs/Image depth message (16UC1 mm or 32FC1 meters) to uint16 mm."""
    enc = str(msg.encoding).lower()
    h, w = int(msg.height), int(msg.width)
    if enc in ("16uc1", "mono16"):
        return np.frombuffer(msg.data, dtype=np.uint16).reshape((h, w))
    if enc == "32fc1":
        arr = np.frombuffer(msg.data, dtype=np.float32).reshape((h, w))
        mm = np.where(np.isfinite(arr) & (arr > 0), np.clip(arr * 1000.0, 0, 65535), 0)
        return mm.astype(np.uint16)
    raise ValueError(f"Unsupported ROS depth encoding: {msg.encoding}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Quanta X1 Pro ROS2 Depth -> HTTP 16-bit PNG bridge")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--list-topics", action="store_true", help="Print depth/camera ROS2 topics and exit")
    parser.add_argument("--front-depth", default="/camera_front/aligned_depth_to_color/image_raw")
    parser.add_argument("--front-info", default="/camera_front/aligned_depth_to_color/camera_info")
    parser.add_argument("--left-depth", default="")
    parser.add_argument("--left-info", default="")
    parser.add_argument("--right-depth", default="")
    parser.add_argument("--right-info", default="")
    args = parser.parse_args()

    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, Image as RosImage

    rclpy.init()
    node = Node("amp1_ros_depth_bridge")

    if args.list_topics:
        time.sleep(1.0)
        topics = node.get_topic_names_and_types()
        for name, types in sorted(topics):
            if any(k in name.lower() for k in ("depth", "camera", "cam", "rgb", "realsense", "orbbec")):
                print(f"{name}  {types}")
        node.destroy_node()
        rclpy.shutdown()
        return

    lock = threading.Lock()
    latest_png: dict[str, bytes] = {}
    latest_ts: dict[str, float] = {}
    latest_info: dict[str, dict[str, float]] = {}

    def register_cam(cam_name: str, depth_topic: str, info_topic: str) -> None:
        if not depth_topic:
            return

        def on_depth(msg: RosImage) -> None:
            mm = _decode_depth_to_mm(msg)
            buf = BytesIO()
            Image.fromarray(mm, mode="I;16").save(buf, format="PNG")
            with lock:
                latest_png[cam_name] = buf.getvalue()
                latest_ts[cam_name] = time.time()

        node.create_subscription(RosImage, depth_topic, on_depth, qos_profile_sensor_data)
        print(f"[depth-bridge] subscribed {cam_name} depth -> {depth_topic}", flush=True)

        if info_topic:
            def on_info(msg: CameraInfo) -> None:
                k = msg.k  # 3x3 row-major intrinsic matrix
                with lock:
                    latest_info[cam_name] = {
                        "fx": float(k[0]),
                        "fy": float(k[4]),
                        "cx": float(k[2]),
                        "cy": float(k[5]),
                    }

            node.create_subscription(CameraInfo, info_topic, on_info, qos_profile_sensor_data)
            print(f"[depth-bridge] subscribed {cam_name} info  -> {info_topic}", flush=True)

    register_cam("front", args.front_depth, args.front_info)
    register_cam("left_wrist", args.left_depth, args.left_info)
    register_cam("right_wrist", args.right_depth, args.right_info)

    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *log_args: Any) -> None:
            pass

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/health":
                with lock:
                    body = json.dumps(
                        {
                            "cameras": list(latest_png.keys()),
                            "ages_s": {k: round(time.time() - ts, 3) for k, ts in latest_ts.items()},
                            "intrinsics": latest_info,
                        }
                    ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/depth":
                cam = parse_qs(parsed.query).get("camera", ["front"])[0]
                with lock:
                    png = latest_png.get(cam)
                    info = latest_info.get(cam)
                    ts = latest_ts.get(cam, 0.0)
                if png is None:
                    msg = f"No depth frame received yet for camera={cam}".encode("utf-8")
                    self.send_response(503)
                    self.send_header("Content-Type", "text/plain")
                    self.send_header("Content-Length", str(len(msg)))
                    self.end_headers()
                    self.wfile.write(msg)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(png)))
                self.send_header("X-Depth-Scale", "0.001")
                self.send_header("X-Frame-Age-Sec", f"{time.time() - ts:.3f}")
                if info:
                    self.send_header("X-Camera-Fx", str(info["fx"]))
                    self.send_header("X-Camera-Fy", str(info["fy"]))
                    self.send_header("X-Camera-Cx", str(info["cx"]))
                    self.send_header("X-Camera-Cy", str(info["cy"]))
                self.end_headers()
                self.wfile.write(png)
                return

            self.send_response(404)
            self.end_headers()

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[depth-bridge] serving on http://{args.host}:{args.port} (/health, /depth?camera=front)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

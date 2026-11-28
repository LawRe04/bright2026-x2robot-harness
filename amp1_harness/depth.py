"""Pluggable depth providers (ROS2 hardware RGB-D HTTP bridge or local monocular metric depth)
plus 0ms metric point/box queries and annotated depth colormap rendering for Astra/Argon."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import time
from typing import Any

import httpx
import numpy as np
from PIL import Image, ImageDraw


@dataclass(frozen=True)
class CameraIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    def deproject(self, u: float, v: float, z_m: float) -> tuple[float, float, float]:
        """Convert pixel (u, v) and metric depth z_m to camera-frame (X, Y, Z) in meters."""
        x = (u - self.cx) * z_m / self.fx
        y = (v - self.cy) * z_m / self.fy
        return (x, y, z_m)


@dataclass
class DepthFrame:
    depth_m: np.ndarray  # float32 [H, W], meters (or relative units if is_metric=False); 0 or NaN = invalid
    is_metric: bool
    source: str
    intrinsics: CameraIntrinsics | None = None
    timestamp: float = 0.0


class BaseDepthProvider:
    """Interface for fetching or estimating a depth map for a camera view."""

    available_cameras: tuple[str, ...] = ("front",)

    def get_depth(self, camera: str, rgb_jpeg: bytes) -> DepthFrame:
        raise NotImplementedError


class RosHttpDepthProvider(BaseDepthProvider):
    """Fetch true hardware 16-bit depth PNG + intrinsics headers from `ros_depth_bridge.py` on the robot."""

    def __init__(self, base_url: str, timeout_s: float = 3.0, cameras: tuple[str, ...] = ("front",)):
        self.base_url = base_url.rstrip("/")
        self.available_cameras = cameras
        self.client = httpx.Client(proxy=None, trust_env=False, timeout=timeout_s)

    def get_depth(self, camera: str, rgb_jpeg: bytes) -> DepthFrame:
        resp = self.client.get(f"{self.base_url}/depth", params={"camera": camera})
        resp.raise_for_status()

        img = Image.open(BytesIO(resp.content))
        raw = np.asarray(img, dtype=np.float32)
        if raw.ndim != 2:
            raise ValueError(f"Expected single-channel 16-bit depth PNG, got shape {raw.shape}")

        scale = float(resp.headers.get("X-Depth-Scale", "0.001"))  # default mm -> meters
        depth_m = raw * scale

        intrinsics = None
        if all(h in resp.headers for h in ("X-Camera-Fx", "X-Camera-Fy", "X-Camera-Cx", "X-Camera-Cy")):
            h, w = depth_m.shape
            intrinsics = CameraIntrinsics(
                fx=float(resp.headers["X-Camera-Fx"]),
                fy=float(resp.headers["X-Camera-Fy"]),
                cx=float(resp.headers["X-Camera-Cx"]),
                cy=float(resp.headers["X-Camera-Cy"]),
                width=w,
                height=h,
            )

        return DepthFrame(
            depth_m=depth_m,
            is_metric=True,
            source=f"ros-http:{self.base_url}",
            intrinsics=intrinsics,
            timestamp=time.time(),
        )


class MonocularDepthProvider(BaseDepthProvider):
    """Local monocular metric depth estimator (Depth Anything V2 Metric Indoor via HuggingFace transformers).

    Requires `torch` and `transformers` in the local venv. Fails fast with install instructions if absent.
    """

    def __init__(
        self,
        model_id: str = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",
        device: str = "auto",
    ):
        try:
            import torch
            from transformers import pipeline
        except ImportError as exc:
            raise ImportError(
                "Monocular depth requires `torch` and `transformers`. "
                "Install with: pip install torch transformers accelerate"
            ) from exc

        if device == "auto":
            if torch.backends.mps.is_available():
                resolved_device: Any = "mps"
            elif torch.cuda.is_available():
                resolved_device = 0
            else:
                resolved_device = -1
        else:
            resolved_device = device

        self.model_id = model_id
        self._pipe = pipeline("depth-estimation", model=model_id, device=resolved_device)

    def get_depth(self, camera: str, rgb_jpeg: bytes) -> DepthFrame:
        rgb = Image.open(BytesIO(rgb_jpeg)).convert("RGB")
        out = self._pipe(rgb)
        pred = out["predicted_depth"]
        arr = pred.detach().cpu().numpy().astype(np.float32) if hasattr(pred, "detach") else np.asarray(pred, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[0]
        # Resize back to exact RGB resolution so 0..1000 pixel queries align 1:1
        if arr.shape != (rgb.height, rgb.width):
            arr = np.asarray(
                Image.fromarray(arr).resize((rgb.width, rgb.height), Image.Resampling.BILINEAR),
                dtype=np.float32,
            )
        is_metric = "metric" in self.model_id.lower()
        return DepthFrame(
            depth_m=arr,
            is_metric=is_metric,
            source=f"monocular:{self.model_id}",
            intrinsics=None,
            timestamp=time.time(),
        )


def _turbo_lut() -> np.ndarray:
    """Compact 256x3 perceptual depth colormap LUT (near=warm red/yellow, far=cool blue/indigo)."""
    anchors = np.array(
        [
            [0.00, 180, 20, 40],    # very near: crimson
            [0.25, 245, 130, 35],   # near: orange
            [0.50, 245, 225, 70],   # mid: yellow
            [0.75, 50, 185, 165],   # far: teal
            [1.00, 35, 60, 175],    # very far: deep blue
        ],
        dtype=np.float32,
    )
    xs = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    lut = np.zeros((256, 3), dtype=np.uint8)
    for c in range(3):
        lut[:, c] = np.clip(np.interp(xs, anchors[:, 0], anchors[:, c + 1]), 0, 255).astype(np.uint8)
    return lut


_LUT = _turbo_lut()


def _valid_mask(depth_m: np.ndarray) -> np.ndarray:
    return np.isfinite(depth_m) & (depth_m > 0.02) & (depth_m < 8.0)


def query_depth_points(
    frame: DepthFrame,
    points_1000: list[list[int]] | None = None,
    box_1000: list[int] | None = None,
    patch_radius: int = 3,
) -> dict[str, Any]:
    """Sample robust median depth and optional 3D camera coordinates at [y, x] (0..1000) points and/or box."""
    depth = frame.depth_m
    h, w = depth.shape
    valid = _valid_mask(depth)

    result: dict[str, Any] = {
        "source": frame.source,
        "is_metric_meters": frame.is_metric,
        "has_intrinsics_3d": frame.intrinsics is not None,
        "resolution": [w, h],
    }

    if np.any(valid):
        vvals = depth[valid]
        result["scene_depth_range_m"] = {
            "p05": round(float(np.percentile(vvals, 5)), 3),
            "median": round(float(np.median(vvals)), 3),
            "p95": round(float(np.percentile(vvals, 95)), 3),
        }
    else:
        result["scene_depth_range_m"] = None

    if box_1000 is not None:
        ymin, xmin, ymax, xmax = [int(v) for v in box_1000]
        x0 = max(0, min(w - 1, round(xmin * w / 1000)))
        y0 = max(0, min(h - 1, round(ymin * h / 1000)))
        x1 = max(x0 + 1, min(w, round(xmax * w / 1000)))
        y1 = max(y0 + 1, min(h, round(ymax * h / 1000)))
        roi = depth[y0:y1, x0:x1]
        roi_valid = _valid_mask(roi)
        ratio = float(np.mean(roi_valid))
        if np.any(roi_valid):
            rv = roi[roi_valid]
            result["box_stats_m"] = {
                "box_1000": [ymin, xmin, ymax, xmax],
                "p10_nearest": round(float(np.percentile(rv, 10)), 3),
                "median": round(float(np.median(rv)), 3),
                "p90_farthest": round(float(np.percentile(rv, 90)), 3),
                "valid_ratio": round(ratio, 3),
            }
        else:
            result["box_stats_m"] = {"box_1000": [ymin, xmin, ymax, xmax], "valid_ratio": 0.0}

    queried: list[dict[str, Any]] = []
    if points_1000:
        for idx, pt in enumerate(points_1000):
            py, px = int(pt[0]), int(pt[1])
            u = max(0, min(w - 1, round(px * w / 1000)))
            v = max(0, min(h - 1, round(py * h / 1000)))
            patch = depth[max(0, v - patch_radius) : min(h, v + patch_radius + 1), max(0, u - patch_radius) : min(w, u + patch_radius + 1)]
            pv = patch[_valid_mask(patch)]
            entry: dict[str, Any] = {"id": f"P{idx}", "yx_1000": [py, px], "uv": [u, v]}
            if pv.size > 0:
                z = float(np.median(pv))
                entry["depth_m"] = round(z, 4)
                if frame.intrinsics is not None:
                    x3, y3, z3 = frame.intrinsics.deproject(float(u), float(v), z)
                    entry["camera_xyz_m"] = [round(x3, 4), round(y3, 4), round(z3, 4)]
            else:
                entry["depth_m"] = None
            queried.append(entry)

    result["points"] = queried

    # Compute pairwise deltas from P0 to P1..Pn for direct spatial reasoning (e.g. gripper vs target)
    if len(queried) >= 2 and queried[0].get("depth_m") is not None:
        p0 = queried[0]
        deltas: list[dict[str, Any]] = []
        for p in queried[1:]:
            if p.get("depth_m") is None:
                continue
            d: dict[str, Any] = {
                "from": p0["id"],
                "to": p["id"],
                "dz_m": round(float(p["depth_m"]) - float(p0["depth_m"]), 4),
            }
            if "camera_xyz_m" in p0 and "camera_xyz_m" in p:
                v0 = np.asarray(p0["camera_xyz_m"], dtype=float)
                v1 = np.asarray(p["camera_xyz_m"], dtype=float)
                diff = v1 - v0
                d["dxyz_camera_m"] = [round(float(x), 4) for x in diff]
                d["dist_3d_m"] = round(float(np.linalg.norm(diff)), 4)
            deltas.append(d)
        if deltas:
            result["deltas_from_P0"] = deltas

    return result


def render_depth_colormap_jpeg(
    frame: DepthFrame,
    points_1000: list[list[int]] | None = None,
    box_1000: list[int] | None = None,
    quality: int = 88,
) -> bytes:
    """Render an annotated pseudo-color depth map JPEG (warm=near, cool=far) with distance legend & markers."""
    depth = frame.depth_m
    h, w = depth.shape
    valid = _valid_mask(depth)

    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    if np.any(valid):
        vvals = depth[valid]
        d_min = float(np.percentile(vvals, 2))
        d_max = float(np.percentile(vvals, 98))
        if d_max <= d_min + 1e-4:
            d_max = d_min + 0.1
        norm = np.clip((depth - d_min) / (d_max - d_min), 0.0, 1.0)
        idx = (norm * 255).astype(np.uint8)
        rgb[valid] = _LUT[idx[valid]]
    else:
        d_min, d_max = 0.0, 1.0

    # Add a 26px legend bar at the bottom
    bar_h = 26
    canvas = Image.new("RGB", (w, h + bar_h), color=(18, 22, 28))
    canvas.paste(Image.fromarray(rgb), (0, 0))
    draw = ImageDraw.Draw(canvas)

    # Gradient bar inside legend
    grad_w = max(60, w - 160)
    gx0 = (w - grad_w) // 2
    for i in range(grad_w):
        c = tuple(int(v) for v in _LUT[int(i * 255 / max(1, grad_w - 1))])
        draw.line([(gx0 + i, h + 7), (gx0 + i, h + 18)], fill=c)

    unit = "m" if frame.is_metric else "rel"
    draw.text((8, h + 6), f"NEAR {d_min:.2f}{unit}", fill=(255, 190, 120))
    draw.text((w - 76, h + 6), f"FAR {d_max:.2f}{unit}", fill=(140, 190, 255))

    # Optional bounding box overlay
    if box_1000 is not None:
        ymin, xmin, ymax, xmax = [int(v) for v in box_1000]
        x0 = max(0, min(w - 1, round(xmin * w / 1000)))
        y0 = max(0, min(h - 1, round(ymin * h / 1000)))
        x1 = max(x0 + 1, min(w - 1, round(xmax * w / 1000)))
        y1 = max(y0 + 1, min(h - 1, round(ymax * h / 1000)))
        draw.rectangle([x0, y0, x1, y1], outline=(255, 255, 255), width=2)

    # Optional queried point crosshairs + numeric labels
    if points_1000:
        stats = query_depth_points(frame, points_1000=points_1000)
        for p in stats["points"]:
            u, v = p["uv"]
            z = p.get("depth_m")
            label = f"{p['id']}:{z:.2f}{unit}" if z is not None else f"{p['id']}:N/A"
            draw.ellipse([u - 5, v - 5, u + 5, v + 5], outline=(255, 255, 255), width=2)
            draw.line([(u - 8, v), (u + 8, v)], fill=(255, 255, 255), width=1)
            draw.line([(u, v - 8), (u, v + 8)], fill=(255, 255, 255), width=1)
            tx = min(max(4, u + 8), max(4, w - 78))
            ty = min(max(4, v - 14), max(4, h - 18))
            draw.rectangle([tx - 2, ty - 1, tx + 74, ty + 13], fill=(0, 0, 0))
            draw.text((tx, ty), label, fill=(255, 255, 120))

    buf = BytesIO()
    canvas.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()

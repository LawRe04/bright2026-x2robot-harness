"""Local Mission-Control Web Console for AMP1 Agent Harness (live reasoning/frames + start/stop controls)."""

from __future__ import annotations

import argparse
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
UI_HTML_PATH = Path(__file__).resolve().parent / "web_ui.html"
DEFAULT_ENV_FILE = REPO_ROOT / "agent_harness" / ".env.local"
DEFAULT_LOG_ROOT = REPO_ROOT / "logs"


def detect_local_ip(target_host: str = "10.230.24.19") -> str:
    """Detect local LAN IP routed toward the robot without shelling out."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect((target_host, 80))
        return str(sock.getsockname()[0])
    except OSError:
        return "127.0.0.1"
    finally:
        sock.close()


def load_dotenv_file(path: Path) -> dict[str, str]:
    """Parse simple KEY=VALUE lines from `.env.local` for child Harness subprocess."""
    env: dict[str, str] = {}
    if not path.exists():
        return env
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k:
            env[k] = v
    return env


def parse_session_snapshot(session_dir: Path) -> dict[str, Any]:
    """Read `events.jsonl` and `frames/` for one session into a compact UI-ready snapshot."""
    events_path = session_dir / "events.jsonl"
    frames_dir = session_dir / "frames"

    raw_events: list[dict[str, Any]] = []
    if events_path.exists():
        for line in events_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                raw_events.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    frame_files: list[str] = []
    if frames_dir.exists():
        frame_files = [
            p.name for p in sorted(frames_dir.glob("*.jpg"), key=lambda p: p.stat().st_mtime)
        ]

    # Map tool tag prefix -> sorted frame filenames
    frames_by_tag: dict[str, list[str]] = {}
    latest_cams: dict[str, str | None] = {
        "front": None,
        "left_wrist": None,
        "right_wrist": None,
        "front_depth": None,
    }
    for fname in frame_files:
        if fname.endswith("_front_depth.jpg"):
            latest_cams["front_depth"] = fname
            prefix = fname[: -len("_front_depth.jpg")]
        elif fname.endswith("_front.jpg"):
            latest_cams["front"] = fname
            prefix = fname[: -len("_front.jpg")]
        elif fname.endswith("_left_wrist.jpg"):
            latest_cams["left_wrist"] = fname
            prefix = fname[: -len("_left_wrist.jpg")]
        elif fname.endswith("_right_wrist.jpg"):
            latest_cams["right_wrist"] = fname
            prefix = fname[: -len("_right_wrist.jpg")]
        elif fname.endswith("_crop.jpg"):
            # e.g. t05_crop_zoom_front_crop.jpg
            parts = fname.split("_")
            prefix = "_".join(parts[:-2]) if len(parts) > 2 else fname
        else:
            prefix = fname.rsplit(".", 1)[0]
        frames_by_tag.setdefault(prefix, []).append(fname)

    # Build structured turn timeline + live chunk stats + working memory
    turns: list[dict[str, Any]] = []
    turn_map: dict[int, dict[str, Any]] = {}
    chunks: list[dict[str, Any]] = []
    working_memory: dict[str, Any] = {}
    meta: dict[str, Any] = {
        "session": session_dir.name,
        "started_ts": None,
        "last_ts": None,
        "completed": False,
        "total_chunks": 0,
        "demo": "",
        "case": None,
    }

    for ev in raw_events:
        etype = ev.get("event")
        ts = ev.get("ts")
        if ts is not None:
            if meta["started_ts"] is None:
                meta["started_ts"] = ts
            meta["last_ts"] = ts

        if etype == "amp1_start":
            meta["demo"] = ev.get("demo", "")
            meta["case"] = ev.get("case")
        elif etype == "agent_turn":
            tnum = int(ev.get("turn", len(turns) + 1))
            entry = {
                "turn": tnum,
                "ts": ts,
                "think_s": ev.get("think_s"),
                "text": ev.get("text", ""),
                "tool_calls": ev.get("tool_calls", []),
                "results": [],
            }
            turns.append(entry)
            turn_map[tnum] = entry
        elif etype == "tool_result":
            tnum = int(ev.get("turn", 0))
            tag = str(ev.get("tag") or "")
            tool_name = str(ev.get("tool") or "")
            # Fallback tag resolution for older logs without explicit `tag` field
            if not tag:
                candidate = f"t{tnum:02d}_{tool_name}"
                if candidate in frames_by_tag:
                    tag = candidate
            res_payload = ev.get("result") or {}
            if tool_name == "update_memory" and isinstance(res_payload.get("working_memory"), dict):
                working_memory = res_payload["working_memory"]
            item = {
                "ts": ts,
                "tag": tag,
                "tool": tool_name,
                "args": ev.get("args", {}),
                "result": res_payload,
                "frames": frames_by_tag.get(tag, []),
            }
            if tnum in turn_map:
                turn_map[tnum]["results"].append(item)
            else:
                turns.append({"turn": tnum, "ts": ts, "think_s": None, "text": "", "tool_calls": [], "results": [item]})
        elif etype == "chunk":
            chunks.append(ev)
            meta["total_chunks"] = int(ev.get("chunk", len(chunks)))
        elif etype == "task_completed":
            meta["completed"] = True

    return {
        "meta": meta,
        "latest_cams": latest_cams,
        "working_memory": working_memory,
        "latest_chunk": chunks[-1] if chunks else None,
        "recent_chunks": chunks[-20:],
        "turns": turns,
        "frame_count": len(frame_files),
    }


def _expect_ssh_command(host: str, user: str, password: str, remote_cmd: str, timeout: int = -1) -> list[str]:
    """Build an `expect` invocation for password-authenticated SSH to the robot."""
    # Escape characters meaningful inside Tcl double quotes
    tcl_pass = password.replace("\\", "\\\\").replace('"', '\\"').replace("$", "\\$").replace("[", "\\[")
    tcl_cmd = remote_cmd.replace("\\", "\\\\").replace('"', '\\"').replace("$", "\\$").replace("[", "\\[")
    script = (
        f"set timeout {timeout}\n"
        f'spawn ssh -tt -o StrictHostKeyChecking=no {user}@{host} "{tcl_cmd}"\n'
        "expect {\n"
        f'  "password:" {{ send "{tcl_pass}\\r"; exp_continue }}\n'
        "  eof\n"
        "}\n"
    )
    return ["expect", "-c", script]


class ProcessManager:
    """Thread-safe lifecycle manager for local amp1_harness and remote Quanta X1 Pro processes."""

    def __init__(self, log_root: Path = DEFAULT_LOG_ROOT, env_file: Path = DEFAULT_ENV_FILE):
        self.log_root = log_root
        self.env_file = env_file
        self._lock = threading.Lock()

        self.harness_proc: subprocess.Popen[str] | None = None
        self.harness_config: dict[str, Any] = {}
        self.harness_logs: deque[str] = deque(maxlen=400)
        self.harness_started_at: float | None = None

        self.robot_proc: subprocess.Popen[str] | None = None
        self.robot_config: dict[str, Any] = {}
        self.robot_logs: deque[str] = deque(maxlen=400)
        self.robot_started_at: float | None = None

    @staticmethod
    def _is_running(proc: subprocess.Popen[str] | None) -> bool:
        return proc is not None and proc.poll() is None

    def _pump_logs(self, proc: subprocess.Popen[str], buf: deque[str], is_harness: bool = False) -> None:
        assert proc.stdout is not None
        auto_homed = False
        for line in proc.stdout:
            clean = line.rstrip("\r\n")
            if clean:
                buf.append(clean)
                if is_harness and not auto_homed and "[amp1] TASK COMPLETED" in clean:
                    auto_homed = True
                    buf.append("[console] Task completed -> auto-homing robot (--home-on-stop)...")
                    threading.Thread(
                        target=self.stop_robot,
                        args=(dict(self.robot_config),),
                        daemon=True,
                    ).start()

    def start_harness(self, cfg: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if self._is_running(self.harness_proc):
                return {"ok": False, "error": "Harness is already running"}

            demo = str(cfg.get("demo", "D3")).upper()
            case_id = int(cfg.get("case", 1))
            port = int(cfg.get("port", 8001))
            backend = str(cfg.get("backend", "openai"))
            effort = str(cfg.get("reasoning_effort", "high"))
            depth_source = str(cfg.get("depth_source", "ros-http"))
            depth_url = str(cfg.get("depth_url", "http://10.230.24.19:8090"))
            lang = str(cfg.get("lang", "zh"))

            cmd = [
                sys.executable,
                "-u",
                "-m",
                "amp1_harness.cli",
                "--host",
                "0.0.0.0",
                "--port",
                str(port),
                "--demo",
                demo,
                "--case",
                str(case_id),
                "--lang",
                lang,
                "--backend",
                backend,
                "--reasoning-effort",
                effort,
                "--vertex-thinking-level",
                effort.upper(),
                "--depth-source",
                depth_source,
                "--depth-url",
                depth_url,
                "--log-dir",
                str(self.log_root),
            ]
            if demo == "CUSTOM" and cfg.get("goal"):
                cmd.extend(["--goal", str(cfg["goal"])])
            if not cfg.get("direct_motion", True):
                cmd.append("--vla-only")
            vla_mode = str(cfg.get("vla_mode") or ("direct_first" if cfg.get("direct_first") else "available"))
            if vla_mode == "direct_first":
                cmd.extend(["--direct-first", "--max-turns", "120"])
            elif vla_mode == "off":
                cmd.extend(["--no-vla", "--max-turns", "120"])
            if cfg.get("early_stop", False):
                cmd.append("--early-stop")
            if cfg.get("auto_summarize", False):
                cmd.append("--auto-summarize")
            if cfg.get("model"):
                cmd.extend(["--model", str(cfg["model"])])

            child_env = os.environ.copy()
            child_env.update(load_dotenv_file(self.env_file))
            child_env["PYTHONUNBUFFERED"] = "1"

            self.harness_logs.clear()
            self.harness_logs.append(f"[console] launching: {' '.join(cmd)}")
            proc = subprocess.Popen(
                cmd,
                cwd=str(REPO_ROOT),
                env=child_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            self.harness_proc = proc
            self.harness_config = dict(cfg)
            self.harness_started_at = time.time()
            threading.Thread(target=self._pump_logs, args=(proc, self.harness_logs, True), daemon=True).start()
            return {"ok": True, "pid": proc.pid, "cmd": cmd}

    def stop_harness(self, wait_for_summarize_s: float = 0.0) -> dict[str, Any]:
        if wait_for_summarize_s > 0.0:
            deadline = time.monotonic() + wait_for_summarize_s
            while time.monotonic() < deadline:
                with self._lock:
                    if not self._is_running(self.harness_proc):
                        break
                    logs = list(self.harness_logs)
                started = any("[amp1:experience] auto-summarizing" in ln for ln in logs)
                finished = any("[amp1:experience] updated" in ln for ln in logs)
                if finished:
                    break
                if not started and time.monotonic() > deadline - (wait_for_summarize_s - 2.0):
                    break
                time.sleep(0.3)

        with self._lock:
            proc = self.harness_proc
            if not self._is_running(proc):
                self.harness_proc = None
                return {"ok": True, "note": "Harness was not running"}
            assert proc is not None
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
            self.harness_logs.append("[console] Harness stopped.")
            self.harness_proc = None
            return {"ok": True}

    def _resolve_robot_pass(self, cfg: dict[str, Any]) -> str:
        raw = str(cfg.get("robot_pass") or os.environ.get("ROBOT_SSH_PASS", "")).strip()
        if raw:
            return raw
        return str(load_dotenv_file(self.env_file).get("ROBOT_SSH_PASS", "")).strip()

    def start_robot(self, cfg: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if self._is_running(self.robot_proc):
                return {"ok": False, "error": "Robot client is already running"}

            robot_host = str(cfg.get("robot_host", "10.230.24.19")).strip()
            robot_user = str(cfg.get("robot_user", "xr")).strip()
            robot_pass = self._resolve_robot_pass(cfg)
            if not robot_pass:
                return {"ok": False, "error": "Missing robot SSH password (enter in UI or set ROBOT_SSH_PASS)"}

            local_ip = str(cfg.get("local_ip") or detect_local_ip(robot_host)).strip()
            port = int(cfg.get("port", 8001))
            infer_type = str(cfg.get("infer_type", "async"))
            algo = "training_time_rtc" if infer_type == "async" else "sync"
            embodiment = str(cfg.get("embodiment", "teletwin_desktop/gripper-g"))

            infer_params = json.dumps(
                {
                    "action_horizon": 32,
                    "control_dt": 0.005,
                    "interpolate_multiplier": 8,
                    "async_params": {
                        "api_schema": "public_v2",
                        "normalization": "provided",
                        "algorithm": algo,
                    },
                },
                separators=(",", ":"),
            )
            return_body = '{"car_pose":false,"head_pose":false,"lift":false}'
            inner_cmd = (
                "bash /opt/xr/bot/x2robot_client/share/x2robot_client/scripts/start_ex001.sh "
                f"--attach --model-address ws://{local_ip}:{port} "
                f"--infer-type {infer_type} "
                "--instruction task_managed_by_amp1_harness "
                f"--embodiment {shlex.quote(embodiment)} "
                "--camera-resize-width 448 "
                f"--return-body {shlex.quote(return_body)} "
                f"--infer-params {shlex.quote(infer_params)} "
                "--home-on-stop"
            )
            remote_cmd = f"docker exec -it ex001_client-robot_client-1 bash -lc {shlex.quote(inner_cmd)}"
            cmd = _expect_ssh_command(robot_host, robot_user, robot_pass, remote_cmd, timeout=-1)

            self.robot_logs.clear()
            self.robot_logs.append(f"[console] starting robot {robot_user}@{robot_host} -> ws://{local_ip}:{port} ({infer_type})")
            proc = subprocess.Popen(
                cmd,
                cwd=str(REPO_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            self.robot_proc = proc
            self.robot_config = {k: v for k, v in cfg.items() if k != "robot_pass"}
            self.robot_started_at = time.time()
            threading.Thread(target=self._pump_logs, args=(proc, self.robot_logs), daemon=True).start()
            return {"ok": True, "pid": proc.pid}

    def stop_robot(self, cfg: dict[str, Any]) -> dict[str, Any]:
        """Send SIGINT directly to `start_ex001.py` inside the robot container so `--home-on-stop` homes cleanly."""
        robot_host = str(cfg.get("robot_host", self.robot_config.get("robot_host", "10.230.24.19"))).strip()
        robot_user = str(cfg.get("robot_user", self.robot_config.get("robot_user", "xr"))).strip()
        robot_pass = self._resolve_robot_pass(cfg)

        remote_note = ""
        if robot_pass:
            remote_cmd = (
                "docker exec ex001_client-robot_client-1 bash -lc "
                "'pkill -INT -f start_ex001.py || true'"
            )
            stop_cmd = _expect_ssh_command(robot_host, robot_user, robot_pass, remote_cmd, timeout=15)
            res = subprocess.run(stop_cmd, capture_output=True, text=True, timeout=20)
            remote_note = f"remote SIGINT exit={res.returncode}"
            self.robot_logs.append(f"[console] sent SIGINT to robot start_ex001.py (--home-on-stop homing) [{remote_note}]")

        with self._lock:
            proc = self.robot_proc
            if self._is_running(proc):
                assert proc is not None
                try:
                    proc.wait(timeout=8.0)
                except subprocess.TimeoutExpired:
                    proc.terminate()
            self.robot_proc = None
        return {"ok": True, "note": remote_note or "stopped local robot ssh handle"}

    def start_depth_bridge(self, cfg: dict[str, Any]) -> dict[str, Any]:
        robot_host = str(cfg.get("robot_host", "10.230.24.19")).strip()
        robot_user = str(cfg.get("robot_user", "xr")).strip()
        robot_pass = self._resolve_robot_pass(cfg)
        if not robot_pass:
            return {"ok": False, "error": "Missing robot SSH password"}

        remote_cmd = (
            "docker exec -d ex001_client-robot_client-1 bash -lc "
            "'source /opt/xr/bot/setup.bash && python3 /tmp/ros_depth_bridge.py --port 8090 "
            "--front-depth /camera_head_front/depth/image_raw "
            "--front-info /camera_head_front/depth/camera_info > /tmp/ros_depth_bridge.log 2>&1'"
        )
        cmd = _expect_ssh_command(robot_host, robot_user, robot_pass, remote_cmd, timeout=15)
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        return {"ok": res.returncode == 0, "returncode": res.returncode}

    def check_depth_health(self, depth_url: str) -> dict[str, Any]:
        try:
            with httpx.Client(proxy=None, trust_env=False, timeout=1.2) as client:
                r = client.get(f"{depth_url.rstrip('/')}/health")
                r.raise_for_status()
                return {"ok": True, "url": depth_url, "health": r.json()}
        except Exception as exc:
            return {"ok": False, "url": depth_url, "error": str(exc)}

    def wait_port_ready(self, port: int, timeout_s: float = 5.0) -> bool:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                sock.settimeout(0.25)
                if sock.connect_ex(("127.0.0.1", port)) == 0:
                    return True
            finally:
                sock.close()
            time.sleep(0.15)
        return False

    def list_sessions(self) -> list[str]:
        if not self.log_root.exists():
            return []
        dirs = [p for p in self.log_root.iterdir() if p.is_dir() and "amp1" in p.name]
        dirs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return [p.name for p in dirs[:25]]

    def status_payload(self, selected_session: str | None = None, depth_url: str = "http://10.230.24.19:8090") -> dict[str, Any]:
        sessions = self.list_sessions()
        active_name = selected_session if (selected_session and selected_session in sessions) else (sessions[0] if sessions else None)
        session_data = parse_session_snapshot(self.log_root / active_name) if active_name else None

        with self._lock:
            h_running = self._is_running(self.harness_proc)
            r_running = self._is_running(self.robot_proc)
            h_pid = self.harness_proc.pid if h_running and self.harness_proc else None
            r_pid = self.robot_proc.pid if r_running and self.robot_proc else None
            h_logs = list(self.harness_logs)[-120:]
            r_logs = list(self.robot_logs)[-120:]

        return {
            "ts": time.time(),
            "local_ip": detect_local_ip(),
            "has_env_ssh_pass": bool(self._resolve_robot_pass({})),
            "harness": {"running": h_running, "pid": h_pid, "config": self.harness_config, "logs": h_logs},
            "robot": {"running": r_running, "pid": r_pid, "config": self.robot_config, "logs": r_logs},
            "depth_bridge": self.check_depth_health(depth_url),
            "sessions": sessions,
            "active_session": active_name,
            "session_data": session_data,
        }


def make_handler(mgr: ProcessManager):
    class ConsoleHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            pass

        def _send_json(self, obj: dict[str, Any], code: int = 200) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return {}
            data = self.rfile.read(length)
            return json.loads(data.decode("utf-8")) if data else {}

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path in ("/", "/index.html"):
                html = UI_HTML_PATH.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return

            if path == "/api/status":
                qs = parse_qs(parsed.query)
                sel = qs.get("session", [None])[0]
                depth_url = qs.get("depth_url", ["http://10.230.24.19:8090"])[0]
                self._send_json(mgr.status_payload(selected_session=sel, depth_url=depth_url))
                return

            if path.startswith("/api/frame/"):
                parts = path[len("/api/frame/") :].split("/")
                if len(parts) != 2 or any(".." in p or "/" in p or "\\" in p for p in parts):
                    self.send_error(400, "Invalid frame path")
                    return
                session_name, fname = parts
                fpath = mgr.log_root / session_name / "frames" / fname
                if not fpath.is_file():
                    self.send_error(404, "Frame not found")
                    return
                data = fpath.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            self.send_error(404, "Not found")

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            body = self._read_json_body()

            if path == "/api/harness/start":
                self._send_json(mgr.start_harness(body))
                return
            if path == "/api/harness/stop":
                self._send_json(mgr.stop_harness())
                return
            if path == "/api/robot/start":
                self._send_json(mgr.start_robot(body))
                return
            if path == "/api/robot/stop":
                self._send_json(mgr.stop_robot(body))
                return
            if path == "/api/depth_bridge/start":
                self._send_json(mgr.start_depth_bridge(body))
                return
            if path == "/api/start_all":
                h_res = mgr.start_harness(body)
                if not h_res.get("ok") and "already running" not in str(h_res.get("error", "")):
                    self._send_json({"ok": False, "stage": "harness", **h_res}, code=400)
                    return
                port = int(body.get("port", 8001))
                if not mgr.wait_port_ready(port, timeout_s=6.0):
                    self._send_json({"ok": False, "stage": "harness", "error": f"Port {port} did not become ready"}, code=500)
                    return
                r_res = mgr.start_robot(body)
                self._send_json({"ok": r_res.get("ok", False), "harness": h_res, "robot": r_res})
                return
            if path == "/api/stop_all":
                r_res = mgr.stop_robot(body)
                wait_s = 25.0 if mgr.harness_config.get("auto_summarize") else 0.0
                h_res = mgr.stop_harness(wait_for_summarize_s=wait_s)
                self._send_json({"ok": True, "robot": r_res, "harness": h_res})
                return

            self.send_error(404, "Not found")

    return ConsoleHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="AMP1 Agent Harness Live Mission-Control Web Console")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--log-dir", default=str(DEFAULT_LOG_ROOT))
    args = parser.parse_args()

    mgr = ProcessManager(log_root=Path(args.log_dir))
    server = ThreadingHTTPServer((args.host, args.port), make_handler(mgr))
    print(f"[web-console] open http://{args.host}:{args.port} (local LAN IP: {detect_local_ip()})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[web-console] shutting down ...", flush=True)
    finally:
        mgr.stop_harness()
        server.server_close()


if __name__ == "__main__":
    main()

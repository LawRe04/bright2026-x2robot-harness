# BRIGHT 2026 System 1 + System 2 Harness（WALL-OSS 1.0 + `gpt-6.2-astra` / `deepseek-flash`）

融合 **AMP1**（语义接地、`crop_zoom` 局部放大、校验恢复、跨轮自总结经验记忆）+ **Hi-VLA**（Options 分层调度、结构化记忆摘要、后置条件门控、单臂阶段闲置臂冻结）+ **NeurIPS 2026 TUD**（跨步动作离散度自适应触发），专为 **无 WebUI、纯终端启动** 的量子1号 Pro 比赛环境设计。

## 现场网络配置（已验证连通）

| 角色 | 地址 / 端口 | 说明 |
| --- | --- | --- |
| 机器人本体（Quanta X1 Pro） | `10.230.24.19` | SSH (`22`) 与 Portainer (`9000`) 均已测通 |
| 本机电脑（运行 Harness） | `10.230.24.107`（Wi-Fi `en0`） | 若重新联网或改有线，执行 `ipconfig getifaddr en0` 确认最新 IP |
| 上游 WALL-OSS 1.0 API | `wss://maas-api.x2robot.com/v1/vla/wallx` | `relay.py` 内置 `proxy=None` 直连，不绕代理 |
| System 2 Planner / 自总结 | `gpt-6.2-astra` (`https://api.openai.com/v1`) | 经本机代理 `http://127.0.0.1:7897` 访问，自动读取 `/Users/lawre/x2robot/gptapi.txt` |
| System 2 Verifier ($\beta$ 门控) | `deepseek-flash` (`https://api.deepseek.com`) | **直连不走代理**，自动读取 `/Users/lawre/x2robot/dsapi.txt` |
| 备选后端（`--backend vertex`） | Vertex AI `gemini-4-argon` (`global`) | 经本机代理访问，`--backend dual-openai` 为默认 |

> 注意：如现场机器人访问本机 `8001` 端口受阻，请确认 macOS 防火墙允许 Python 接收传入连接，且切勿把 `--model-address` 填成 `127.0.0.1`。

---

## 1. 激活环境与离线自检（无需真机、无需 API Key）

项目虚拟环境已建好在 `/Users/lawre/x2robot/.venv`：

```bash
cd /Users/lawre/x2robot
source .venv/bin/activate

# 如在新机器上部署，先装依赖：
# python3 -m venv .venv && source .venv/bin/activate && python -m pip install -r agent_harness/requirements.txt

# 离线协议与状态机全链路单测
python -m unittest discover -s agent_harness/tests -v
```

---

## 2. 本机配置环境变量

```bash
# 1) 上游 WALL-OSS 1.0 API（二选一：WALLX_API_KEY 或 WALLX_HEADERS_FILE）
export WALLX_ENDPOINT="wss://maas-api.x2robot.com/v1/vla/wallx"
export WALLX_API_KEY="<你的WALLX_API_KEY>"

# 2) Vertex AI 代理与认证（确保局域网机器人 IP 不走代理）
export HTTP_PROXY="http://127.0.0.1:7897"
export HTTPS_PROXY="http://127.0.0.1:7897"
export NO_PROXY="localhost,127.0.0.1,::1,10.230.24.19"

# 确保已完成 gcloud auth application-default login 或设置 GOOGLE_APPLICATION_CREDENTIALS
export GOOGLE_CLOUD_PROJECT="<你的GCP项目ID>"
export GOOGLE_CLOUD_LOCATION="global"            # 或 us-central1，按所选模型可用区域填写
export VERTEX_PLANNER_MODEL="<Vertex模型ID>"     # 例如 Gemini 4 Argon / gemini-2.5-pro
export VERTEX_VERIFIER_MODEL="<可选快模型ID>"    # 不填则复用 planner 模型并设 thinking_budget=0
```

---

## 3. 本机启动 Harness

**第一步：先跑透传验证（确认 `10.230.24.19` 能连上本机 `8001` 且 raw JPEG `bytes` 正常）**

```bash
python -m agent_harness.cli --host 0.0.0.0 --port 8001 --demo D1 --passthrough
```

**第二步：启动 System 1 + System 2（默认中文指令，可用 `--lang en` 切换英文对比）**

```bash
python -m agent_harness.cli \
  --host 0.0.0.0 --port 8001 \
  --demo D4 --case 1 --lang zh
```

- 支持 `--demo D1 | D2 | D3 | D4 | D5 | CUSTOM`（`CUSTOM` 需配合 `--goal "你的任务描述"`）。
- 本地黑匣子事件日志与关键帧会自动保存在 `logs/<时间戳>_<Demo>_case<N>/`。

---

## 4. 机器人终端连接本机 Harness（`10.230.24.19`）

通过 SSH 登录机器人并进入 client 容器（或浏览器打开 `http://10.230.24.19:9000`，账号 `admin` / 密码 `xsquarerobot` 打开容器终端）：

```bash
ssh xr@10.230.24.19
docker exec -it ex001_client-robot_client-1 bash
```

**方式 A：TT-RTC 异步模式（默认推荐，仅双臂）**

```bash
bash /opt/xr/bot/x2robot_client/share/x2robot_client/scripts/start_ex001.sh \
  --attach \
  --model-address ws://10.230.24.107:8001 \
  --infer-type async \
  --instruction "task_managed_by_harness" \
  --embodiment teletwin_desktop/gripper-g \
  --camera-resize-width 448 \
  --return-body '{"car_pose":false,"head_pose":false,"lift":false}' \
  --infer-params '{"action_horizon":32,"control_dt":0.005,"interpolate_multiplier":8,"async_params":{"api_schema":"public_v2","normalization":"provided","algorithm":"training_time_rtc"}}' \
  --home-on-stop
```

**方式 B：Sync 同步模式（备选，仅双臂）**

```bash
bash /opt/xr/bot/x2robot_client/share/x2robot_client/scripts/start_ex001.sh \
  --attach \
  --model-address ws://10.230.24.107:8001 \
  --infer-type sync \
  --instruction "task_managed_by_harness" \
  --embodiment teletwin_desktop/gripper-g \
  --return-body '{"car_pose":false,"head_pose":false,"lift":false}' \
  --infer-params '{"action_horizon":32,"control_dt":0.005,"interpolate_multiplier":8,"async_params":{"api_schema":"public_v2","normalization":"provided","algorithm":"sync"}}' \
  --home-on-stop
```

---

## 5. 停止、手动回零与双终端录包

- **正常结束**：在机器人推理终端按一次 `Ctrl+C`（因带 `--home-on-stop`，机械臂会自动回零），确认停止后再关本机 Harness。
- **远程强制停止残留进程**：`start_ex001.sh` 会拉起 `start_ex001.py`，如需远程清理，请执行 `pkill -INT -f "start_ex001|infer_session"`，再执行下方回零。
- **手动回零兜底**（仅双臂，`mode 9 → 1`，在 client 容器内执行）：

```bash
source /opt/xr/bot/setup.bash
ros2 service call /realtime_controller_manager/switch_controller_mode \
  protocol/srv/SwitchControllerMode "{mode: 9}"
ros2 service call /realtime_controller_manager/switch_controller_mode \
  protocol/srv/SwitchControllerMode "{mode: 1}"
```

- **双终端手动录包**（在机器人宿主机另开终端 A，模型就绪准备动作时再开录；静止约 30 秒会自动取消录制）：

```bash
docker exec -it ex001-recorder-1 bash
source /opt/xr/bot/setup.bash
bag="d4_case1_$(date +%Y%m%d_%H%M%S)"

# 开始录制（返回 res=True 后再在终端 B 启动推理）
ros2 service call /bag_recorder/recorder_act protocol/srv/RecorderAct \
  "{act: 1, bag_name: '$bag', bag_process_mode: 1}"

# 推理结束退出后停止并封包（存于 /home/xr/bagfiles/bags_local/）
ros2 service call /bag_recorder/recorder_act protocol/srv/RecorderAct \
  "{act: 3, bag_name: '$bag', bag_process_mode: 1}"
```

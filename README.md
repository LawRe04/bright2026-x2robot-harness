# BRIGHT 2026 — 李锐组（06 工位「我们会赢对不队」）System 1 + System 2 Harness

面向 Quanta X1 Pro（量子 1 号 Pro）的具身智能双系统 Harness：

- **System 1（底层 VLA）**：官方 WALL-OSS 1.0 API（`wss://maas-api.x2robot.com/v1/vla/wallx`，支持 Sync 与 TT-RTC）
- **System 2（上层认知闭环）**：
  - Planner / 跨轮自总结：`gpt-6.2-astra`（OpenAI 兼容接口，经代理）
  - Fast Verifier（$\beta$ 门控）：`deepseek-flash`（直连）
  - 备选后端：`--backend vertex`（Vertex AI `gemini-4-argon`）

## 目录结构

```text
.
├── agent_harness/                # 核心代码包
│   ├── cli.py                    # 命令行入口
│   ├── relay.py                  # 异步双回路 WebSocket Harness
│   ├── protocol.py               # MessagePack / 图像编解码 / 运动看门狗 (TUD)
│   ├── state.py                  # Hi-VLA Blackboard 与 JSONL 日志器
│   ├── tasks.py                  # D1–D5 半结构化任务图与规则
│   ├── openai_agent.py           # gpt-6.2-astra + deepseek-flash 双模型代理
│   ├── vertex_agent.py           # Vertex AI 备选后端 + MockSystem2Agent
│   ├── experience.py             # AMP1 跨轮自总结经验记忆读写
│   ├── tools.py                  # 本地 0ms 工具（crop_zoom、网格叠加、汉诺塔求解器）
│   ├── experience/               # 按 Demo 沉淀的跨轮经验 JSON（如 D3.json）
│   ├── tests/test_harness.py     # 离线单元测试
│   ├── .env.example              # 环境变量模板（复制到 .env.local 使用）
│   └── README.md                 # 详细现场联调与机器人启动命令
├── logs/EXPERIMENT_LOG.md        # 实机实验复盘日志（原始帧与 JSONL 已 gitignore）
├── BRIGHT2026_比赛指南.html       # 比赛规则与评分速查页
├── System1+2_Harness架构设计方案.html # 架构设计文档
└── 李锐组 评测集（A 榜）.md       # A 榜任务规格说明
```

## 队友拉取后快速上手

```bash
# 1. 创建虚拟环境并安装依赖（推荐 Python 3.11+）
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r agent_harness/requirements.txt

# 2. 运行离线全链路单元测试（无需真机、无需 API Key）
python -m unittest discover -s agent_harness/tests -v

# 3. 本地配置密钥（以下文件均已加入 .gitignore，不会提交到 Git）
cp agent_harness/.env.example agent_harness/.env.local
chmod 600 agent_harness/.env.local
# 编辑 agent_harness/.env.local 填入 WALLX_API_KEY
# 并在仓库根目录分别写入 OpenAI / DeepSeek Key 到 gptapi.txt 和 dsapi.txt（或设置对应环境变量）
```

真机连接与启动命令详见 [agent_harness/README.md](agent_harness/README.md)。

## 协作规范

- **严禁提交密钥**：`gptapi.txt`、`dsapi.txt`、`agent_harness/.env.local` 均已忽略，提交前用 `git status` 确认无密钥文件。
- **分支协作**：建议每人从 `main` 切功能分支开发（例如 `git checkout -b feat/d4-hanoi`），跑通离线单测后再提 PR 合并到 `main`。
- **实机复盘**：每次真机调优后更新 `logs/EXPERIMENT_LOG.md` 与 `agent_harness/experience/<DEMO>.json`，便于团队同步经验。

# BRIGHT 2026 实机实验复盘日志（李锐组 · 06 工位）

记录每次实机运行的配置、阶段结果、关键帧、失败归因与下轮改进（Actor–Reflector 闭环复盘）。

---

## Run #1 — `20261127_172444_D3_case1`（D3 无散落木珠首测）

- **时间**：2026-11-27 17:24 ~ 17:27
- **硬件 / 网络**：`10.230.24.19` (`quanta_x1_pro/gripper-g`, Sync) ↔ 本机 `10.230.24.107:8001` (Wi-Fi)
- **模型配置**：WALL-OSS 1.0 (Sync) + Vertex AI `gemini-4-argon` (`global`, planner=`LOW`, verifier=`LOW`, `lang=zh`)
- **日志目录**：[logs/20261127_172444_D3_case1](file:///Users/lawre/x2robot/logs/20261127_172444_D3_case1/events.jsonl)

### 阶段表现
1. **`MOVE_BOWL_TO_TRAY`（成功 ✓）**：左臂在 17 轮内（约 34s）将左侧深棕色圆碗稳稳放入中央木托盘正中并松爪；`gemini-4-argon` 准确识别完成并切入阶段 2。
   - 关键帧：[c17_e1_stage_max_chunks_front.jpg](file:///Users/lawre/x2robot/logs/20261127_172444_D3_case1/frames/c17_e1_stage_max_chunks_front.jpg)
2. **`POUR_GRAIN`（部分完成 / 挂死中断 ✗）**：
   - 第 20~28 轮：右臂准确抓起右侧透明储料罐并移到木托盘上方（[c28_e2_heartbeat_front.jpg](file:///Users/lawre/x2robot/logs/20261127_172444_D3_case1/frames/c28_e2_heartbeat_front.jpg)）。
   - 第 28 轮后：后台 Vertex AI 请求因无超时设置挂死 >60s，导致 `sys2_task` 占用无法触发后续校验与重规划；机械臂连跑 35 轮后，右臂把透明罐直接放在了托盘上（未做明显倾斜倒空），闲置左臂顺手把左侧白色废料盒放进了圆碗里（[snap_after_front.jpg](file:///Users/lawre/x2robot/logs/live_check/snap_after_front.jpg)）。
   - 人工安全介入：发 `SIGINT` + `mode 9 → 1` 双臂安全回零。

### 关键实测指标
- WALL-OSS 1.0 单轮 Sync 推理耗时：**`260ms ~ 560ms`**（偶发 1.1s）
- 实测正常运动 `tud` 分布：`0.05 ~ 0.20`；关节最大电流 `cur_max`：`5.1 ~ 13.1`

### 归因与针对 Run #2 的改动
1. **[工程修复]** `VertexSystem2Agent` 加 `HttpOptions(timeout=18_000)`，`relay.py` 加 `asyncio.wait_for(..., timeout=20/22s)` 防止单次网络抖动锁死 System 2。
2. **[阈值校准]** `WatchdogConfig.tud_threshold_sync` 从 `0.09` 调整为 `0.22`。
3. **[指令原子化]** 将 `POUR_GRAIN` 拆为 **`POUR_GRAIN`（强调“右手向左倾斜把棕色木珠全部倒进圆碗，左手保持不动”）** + **`RETURN_JAR`（把空罐放回右侧桌面）**，并在 `hard_rules` 中明确禁止左手触碰白色废料盒。

---

## Run #2 — `20261127_173308_D3_case1`（D3 原子拆分 + 超时防挂死验证）

- **时间**：2026-11-27 17:33 ~ 17:37（约 4 分钟，共 88 轮 chunk）
- **日志目录**：[logs/20261127_173308_D3_case1](file:///Users/lawre/x2robot/logs/20261127_173308_D3_case1/events.jsonl)
- **核心改进验证**：Vertex AI 全程 **0 次挂死**，每次 `sys2_verify` 稳定 **`3.5s ~ 5.5s`**，后台异步完全零阻塞。

### 阶段表现
1. **`MOVE_BOWL_TO_TRAY`（成功 ✓，含自动纠错！）**：
   - 第 8 轮 `stalled` 看门狗触发 → Verifier 识别出左爪空中闭合未抓碗 → Planner 反思修正指令 → 第 17 轮成功抓起深棕色圆碗并放入木托盘中央（[c17_e2_heartbeat_front.jpg](file:///Users/lawre/x2robot/logs/20261127_173308_D3_case1/frames/c17_e2_heartbeat_front.jpg)）。
2. **`POUR_GRAIN`（接近成功 · 差最后 10° 倒出！△）**：
   - 第 34 轮 Verifier 准确发现“左爪仍搭碗沿、右爪抓空”（[c34_e3_heartbeat_front.jpg](file:///Users/lawre/x2robot/logs/20261127_173308_D3_case1/frames/c34_e3_heartbeat_front.jpg)）。
   - 第 44 轮下发指令包含“松开左爪撤回左手”字样 → **副作用：WALL-OSS 在指令里看到“左手”后顺手把左侧白盒端进了木托盘**（[c55_e5_heartbeat_front.jpg](file:///Users/lawre/x2robot/logs/20261127_173308_D3_case1/frames/c55_e5_heartbeat_front.jpg)）。第 52 轮 `gemini-4-argon` 自己反思发现了这个规律（“避免在指令中提左手以防触发左臂抓白盒”）！
   - 第 60 轮切换为纯单步指令 **`抓起右侧透明方罐，将棕色木珠倒入深棕色圆碗`** 后，右臂立刻准确抓起透明罐并悬在圆碗正上方；第 80 轮改发 **`右手向左倾斜透明方罐将棕色木珠倒入深棕色圆碗`** 后，右臂把透明罐大幅倾斜到圆碗正上方，**10 颗木珠全聚在罐口边缘，仅差约 10° 未滚落进碗，随后腕关节停滞**（[c84_e7_stalled_front.jpg](file:///Users/lawre/x2robot/logs/20261127_173308_D3_case1/frames/c84_e7_stalled_front.jpg)）。

### 3 条极具价值的实测规律（直接指导 Run #3 调优）
1. **WALL-OSS 换指令前缀重算开销 = `6.6s ~ 7.7s`（同指令仅 `~300ms`）**：
   - Chunk 29 (`7.7s`)、44 (`7.1s`)、61 (`6.6s`)、81 (`7.0s`) 全部发生在 `instruction` 字符串变更后的首轮！
   - **优化**：不要在第 3 轮就草率判 `failed` 改指令！在 `relay.py` 增加 **`min_chunks_before_fail = 6`**（前 6 轮允许判 `completed` 提速推进，但禁止仅因“还没抓到”就判 `failed` 改指令打断机械臂）。
2. **绝不在单臂指令中提及另一只手（哪怕是“左手保持不动”）**：
   - WALL-OSS 听到“左手”反而容易激活左臂去抓附近白盒！单臂阶段指令**只写动作臂和目标物体**（例如 `"抓起右侧透明方罐，倒出里面的棕色木珠到圆碗里"`）。
3. **透明罐倒珠差最后 10° 的解法**：
   - 从 [c84_e7_stalled_front.jpg](file:///Users/lawre/x2robot/logs/20261127_173308_D3_case1/frames/c84_e7_stalled_front.jpg) 可见：右爪抓在方罐顶部边缘，倾斜到 ~100° 时被方罐底部和腕部姿态限位挡住。
   - **解法**：① 若在倒料阶段检测到 `stalled` 且 Verifier 报告“珠子卡在罐口未落出”，下发更强的翻转/抖动指令 **`把透明方罐彻底倒扣并轻晃，让木珠全部掉进圆碗`**；② 物理/摆场也可同步测试把透明罐再稍微靠近中间或抓罐身中下部。

---

## Run #3 — `20261127_175526_D3_case1`（双模型 `gpt-6.2-astra` + `deepseek-flash` + 自总结记忆首测）

- **时间**：2026-11-27 17:55 ~ 18:00
- **模型配置**：WALL-OSS 1.0 (Sync) + Planner/Summarizer `gpt-6.2-astra`（经本机代理 `127.0.0.1:7897`，平均 ~4.5s）+ Verifier `deepseek-flash`（直连，平均 ~3.5–4.7s）+ 加载 Run #1–#2 自总结经验库 `D3.json`
- **日志目录**：[logs/20261127_175526_D3_case1](file:///Users/lawre/x2robot/logs/20261127_175526_D3_case1/events.jsonl)
- **旧摆场经验归档**：[D3_old_layout_backup.json](file:///Users/lawre/x2robot/agent_harness/experience/D3_old_layout_backup.json)

### 阶段表现
1. **`MOVE_BOWL_TO_TRAY`（成功 ✓）**：左臂顺利将深棕色圆碗放入木托盘中央，三视角确认双爪张开离开碗沿后推进。
2. **`POUR_GRAIN`（被闲置左臂干扰 ✗）**：
   - 进入阶段 2 后，右爪靠近透明罐尚未抬起，**未锁定的闲置左臂自发伸手抓起左侧白色方盒放进了圆碗里**。
   - `gpt-6.2-astra` 准确识别出异常（白盒入碗）并尝试纠偏，但在纠偏时发出过偏底层的几何坐标型措辞（如“将爪尖移到方盒左沿正上方”），WALL-OSS 对这类非动作短语几乎无响应（`pos_delta ≈ 0`），且左臂一度偏移到附近簸箕。
   - 人工叫停复盘，双臂安全回零。

### 暴露的 4 个 Harness 根因与针对 Run #4 的改动
1. **单臂阶段闲置臂物理冻结（`freeze_idle_arm_actions`）**：
   - 在 [protocol.py](file:///Users/lawre/x2robot/agent_harness/protocol.py) 新增 `freeze_idle_arm_actions(reply, obs_state, active_arm)`，由 [relay.py](file:///Users/lawre/x2robot/agent_harness/relay.py) 在返回动作块前把闲置臂的 32 步 `position`/`rotation_rpy`/`gripper` 锁死在当前观测位姿，彻底杜绝闲置臂乱抓无关容器。
2. **原子阶段推进（避免重复 7s 前缀重算与过早跳阶段）**：
   - 在 [relay.py](file:///Users/lawre/x2robot/agent_harness/relay.py) 中，当 Verifier 判定 `completed` 时，先同步请 Planner 以 `mode="substep_done"` 决定 `next_stage_id` 与新指令，再一次性写入 `Blackboard`，消除“先套用模板指令（7s）→ 又被 Planner 改写（再 7s）”的双重延迟，并防止子步骤刚完成就被过早跳过。
3. **VLA 自然动作短语约束**：
   - 在 [openai_agent.py](file:///Users/lawre/x2robot/agent_harness/openai_agent.py) 中限制 Planner 仅输出 8–18 字的自然动作短语（`抓起 / 放到 / 倒入 / 倒扣 / 扫进 / 端起`），禁止输出纯空间微调指令（如“将爪尖移到某沿正上方”）。
4. **道具对调与任务重定义（适配新摆场）**：
   - 用户将道具改为：**右前方白色方盒装满棕色木珠（主料盒）**、**左前方透明方罐为空废料盒**、**左后方深棕色圆碗**、**中央木托盘**、**左远侧簸箕 / 右远侧扫帚**（已由 [snap_new_front.jpg](file:///Users/lawre/x2robot/logs/live_check/snap_new_front.jpg) 确认）。
   - 更新 [tasks.py](file:///Users/lawre/x2robot/agent_harness/tasks.py) 中 D3 阶段序列为 `MOVE_BOWL_TO_TRAY (left)` → `POUR_GRAIN (right)` → `RETURN_BOX (right)` → `SWEEP_AND_DUMP (both, 无散落自动跳过)` → `CARRY_TRAY (both)`，并将旧摆场经验归档至 `D3_old_layout_backup.json`，重建干净的 [D3.json](file:///Users/lawre/x2robot/agent_harness/experience/D3.json)。

---

## Run #4 — `20261127_181128_D3_case1`（新摆场白色主盒 + 4 项 Harness 优化首测）

- **时间**：2026-11-27 18:11 ~ 18:20（共 216 轮 chunk）
- **模型配置**：WALL-OSS 1.0 (Sync) + Planner/Summarizer `gpt-6.2-astra` + Verifier `deepseek-flash` + 闲置臂物理冻结 + 原子阶段推进
- **日志目录**：[logs/20261127_181128_D3_case1](file:///Users/lawre/x2robot/logs/20261127_181128_D3_case1/events.jsonl)
- **自动总结输出**：[D3.json](file:///Users/lawre/x2robot/agent_harness/experience/D3.json)（5 条规则 + 3 条避坑，已自动落盘）

### 阶段表现（重大突破！）
1. **闲置臂冻结 100% 生效 ✓**：全程 216 轮，单臂阶段左臂完全未误碰左前方透明废料盒，彻底消除 Run #1–#3 最大故障源。
2. **`MOVE_BOWL_TO_TRAY`（成功 ✓）**：`e1` 短暂停滞后自动纠偏为 `抓起左后方的深棕色圆碗` 并稳放入中央木托盘，`chunk 41` 切入 `POUR_GRAIN`。
3. **`POUR_GRAIN`（倒出 ~12/15 颗且零散落！最后 3 颗卡盒角 △）**：
   - `e3` 右臂稳定抓起右侧白色方盒移至圆碗上方；`e5` 改发 `把白色方盒朝中央深棕色圆碗倒扣` 启动倾倒，`e6` 改发 `把白盒里的木珠全倒入中央深棕色圆碗` 后，约 **12 颗木珠全部精准滚入圆碗、桌面零散落**！
   - 从 [c210_e11_stalled_right_wrist.jpg](file:///Users/lawre/x2robot/logs/20261127_181128_D3_case1/frames/c210_e11_stalled_right_wrist.jpg) 与 [c210_e11_stalled_front.jpg](file:///Users/lawre/x2robot/logs/20261127_181128_D3_case1/frames/c210_e11_stalled_front.jpg) 可见：右爪夹住白色方盒右侧平直边，倾角达到手腕滚转限位（~80–85°）后无法继续翻过 90°，仅剩最后 **3 颗木珠**排成一排卡在方盒平直内壁边沿未滚出；`deepseek-flash` 精准数出 3 颗余珠坚持未放行归位，后续 6 次空中换提示词均无法突破机械限位。

### 关键洞察（摆场 + Harness 双线优化方向）
1. **摆场/容器侧**：方盒平直边在 ~85° 倾角下对单排最后 3 颗缺少导流坡度；可将白盒**旋转 45°（尖角对准圆碗）**形成导流角，或抬高抓持/留出翻转净空。
2. **Harness 侧**：
   - 阶段 `POUR_GRAIN` 若检测到持续停滞（腕部限位），空中反复换“轻抖/再倾/倒扣”无效；应允许“举高再倒扣”或设置倒料总预算上限（防 8 分钟单 Case 超时，确保拿到归位与双臂端盘高分）。
   - `D3.json` 已记录关键指令序列：`抓起右侧装着木珠的白色小方盒` → `把白色方盒朝中央深棕色圆碗倒扣` → `把白盒里的木珠全倒入中央深棕色圆碗`。

---

## Run #5 — `20261127_182600_D3_case1`（旋转白盒 + 防死磕规则验证）

- **时间**：2026-11-27 18:26 ~ 18:33（共 198 轮 chunk）
- **日志目录**：[logs/20261127_182600_D3_case1](file:///Users/lawre/x2robot/logs/20261127_182600_D3_case1/events.jsonl)
- **自动总结输出**：[D3.json](file:///Users/lawre/x2robot/agent_harness/experience/D3.json)（6 条规则 + 4 条避坑，已自动落盘）

### 阶段表现
1. **`MOVE_BOWL_TO_TRAY`（成功 ✓，更快）**：第 29 轮前视+左腕双确认圆碗稳放中央托盘中央，平滑切入 `POUR_GRAIN`。
2. **`POUR_GRAIN`（右爪空抓卡死 ✗）**：
   - 切入 `POUR_GRAIN` 后，右爪在白色小方盒上方空抓闭合后停滞（`e3–e13` 连续多次重试未夹起白盒）。
   - 防死磕规则判断正确：因碗内尚无木珠，系统未误跳到 `RETURN_BOX`。
   - 从 [c157_e10_stalled_front.jpg](file:///Users/lawre/x2robot/logs/20261127_182600_D3_case1/frames/c157_e10_stalled_front.jpg) 与 [c157_e10_stalled_right_wrist.jpg](file:///Users/lawre/x2robot/logs/20261127_182600_D3_case1/frames/c157_e10_stalled_right_wrist.jpg) 可见两个直接原因：
     1. **放碗后左臂未撤回就被立即冻结在托盘上方**：`MOVE_BOWL_TO_TRAY` 仅松开碗沿就切 `active_arm=right`，导致左臂悬停在圆碗正左上方挡住部分视野与操作空间。
     2. **右爪在白盒上方遮挡前视 + 闭爪后右腕视角完全看不见白盒**：白盒靠右前、旋转后靠近右臂初始位下方，右爪一旦空抓闭爪并微微抬头，前视被右臂挡住、右腕也看不到白盒，WALL-OSS 陷入死局。

### 下一步改进方向
1. **Harness 侧新增“归位撤臂”收尾动作**：在 `MOVE_BOWL_TO_TRAY` 结束后（或直接在 `relay.py` / `protocol.py` 切臂时），让完成任务的左臂先撤回初始等待位（或在 `post_condition` 要求“左臂撤离托盘上方”），避免左臂冻结在托盘正上方挡路。
2. **白盒摆位**：把白盒稍微往**桌面上方/偏内（离右爪起始位稍远 4–5cm）**放，确保前视与右腕相机都能完整看见整个白盒。

---

## Run #6 — `20261127_183531_D3_case1`（阶段 1 自发“松开收回手” + 决定取消物理锁臂）

- **时间**：2026-11-27 18:35 ~ 18:37（61 轮 chunk）
- **日志目录**：[logs/20261127_183531_D3_case1](file:///Users/lawre/x2robot/logs/20261127_183531_D3_case1/events.jsonl)
- **自动总结输出**：[D3.json](file:///Users/lawre/x2robot/agent_harness/experience/D3.json)（新增 `松开中央深棕色圆碗，轻轻收回手` 已验证指令）
- **关键决策**：用户现场观察到物理冻结闲置臂反而破坏 WALL-OSS 的双臂自然避让/协同；停机回零后已在 [relay.py](file:///Users/lawre/x2robot/agent_harness/relay.py) 中移除 `freeze_idle_arm_actions` 调用，恢复完整透传 WALL-OSS 原生双臂动作块。

---

## Run #7 — `20261127_184147_D3_case1`（取消物理锁臂首测）

- **时间**：2026-11-27 18:41 ~ 18:44（57 轮 chunk）
- **日志目录**：[logs/20261127_184147_D3_case1](file:///Users/lawre/x2robot/logs/20261127_184147_D3_case1/events.jsonl)
- **表现**：阶段 1 左爪误夹左前方透明废料盒，`deepseek-flash` 准确识别误抓并触发恢复；随后人工介入复位，`deepseek-flash` 准确触发 `disturbed` 并安全暂停。

---

## Run #8 — `20261127_202327_D3_case1`（从碗已在托盘内续跑，无物理锁臂）

- **时间**：2026-11-27 20:23 ~ 20:30（192 轮 chunk）
- **日志目录**：[logs/20261127_202327_D3_case1](file:///Users/lawre/x2robot/logs/20261127_202327_D3_case1/events.jsonl)
- **表现**：
  - 首帧自动识别深棕色圆碗已直立在托盘内，直接进入抓右侧白盒；
  - 过程中白盒移到托盘左前侧后，`gpt-6.2-astra` 动态改用左臂抓取白盒；
  - 停机前关键帧（[c191_e10_tud_dispersion_front.jpg](file:///Users/lawre/x2robot/logs/20261127_202327_D3_case1/frames/c191_e10_tud_dispersion_front.jpg)）显示：左臂把整个白色方盒连同木珠直接**套放进了深棕色圆碗里面**（WALL-OSS 对“白盒+碗”有较强的套盒/放置先验，而非翻腕倾倒）。

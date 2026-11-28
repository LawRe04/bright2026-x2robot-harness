"""Semi-structured TaskGraph specifications for 李锐组 D1–D5 (aligned with A-set doc)."""

from __future__ import annotations

from .state import StageSpec, TaskSpec


def build_task_spec(demo_id: str, case_id: int = 1, custom_goal: str | None = None) -> TaskSpec:
    key = demo_id.strip().upper()
    if key == "CUSTOM":
        if not custom_goal or not custom_goal.strip():
            raise ValueError("custom_goal is required when demo_id is CUSTOM")
        g = custom_goal.strip()
        return TaskSpec(
            demo_id="CUSTOM",
            name="自定义测试任务",
            k_value=1.0,
            case_id=case_id,
            goal_summary=g,
            hard_rules=["单 Case 限时 8 分钟", "完全自主执行，禁止遥控"],
            distractors=[],
            stages=[
                StageSpec(
                    stage_id="EXECUTE_GOAL",
                    description=g,
                    default_instruction_zh=g,
                    default_instruction_en=g,
                    post_condition=f"任务目标已完成且物体处于稳定状态：{g}",
                    max_chunks=30,
                )
            ],
        )

    builders = {
        "D1": _d1_desk_tidy,
        "D2": _d2_pharmacy,
        "D3": _d3_grain_station,
        "D4": _d4_hanoi,
        "D5": _d5_chemistry,
    }
    if key not in builders:
        raise ValueError(f"Unknown demo_id '{demo_id}'. Expected one of {list(builders)} or CUSTOM.")
    return builders[key](case_id)


def _d1_desk_tidy(case_id: int) -> TaskSpec:
    return TaskSpec(
        demo_id="D1",
        name="智能桌面整理：掀布、分类归位与擦拭",
        k_value=2.4,
        case_id=case_id,
        goal_summary="掀开深蓝毛毡防尘布露出所有木块，将目标色木块归入对应颜色收纳格，推合塑料小抽屉，用方柄海绵擦拭桌面可擦白板笔污渍并将海绵放回原处。",
        hard_rules=[
            "掀布必须使物块全部露出",
            "物块必须归入同色收纳格",
            "小抽屉必须完全推合",
            "污渍区目视无明显残留，且海绵擦必须放回原处",
        ],
        distractors=["绿色木块（主办方相似物，不可误放）", "Case 6 会更换桌垫背景"],
        stages=[
            StageSpec(
                stage_id="LIFT_CLOTH",
                description="掀开深蓝毛毡防尘布，使下方物块全部露出",
                default_instruction_zh="抓取并掀开深蓝色防尘布，把它放到桌面一侧露出所有木块",
                default_instruction_en="grasp and lift the dark blue felt cloth aside to uncover all blocks",
                post_condition="深蓝色防尘布已移开，下方所有木块完全露出无遮挡",
                max_chunks=14,
            ),
            StageSpec(
                stage_id="SORT_BLOCKS",
                description="将目标颜色（红/黄/蓝）木块分类放入双格收纳盘对应同色格内，避开绿色相似物",
                default_instruction_zh="抓起桌面上的目标颜色木块放入对应颜色的收纳格内",
                default_instruction_en="pick up the target colored block and place it into the matching bin slot",
                post_condition="所有目标颜色木块已放入同色收纳格且夹爪已释放，未放入绿色干扰木块",
                fallback_stage="SORT_BLOCKS",
                max_chunks=28,
            ),
            StageSpec(
                stage_id="PUSH_DRAWER",
                description="将打开的塑料小抽屉完全推合",
                default_instruction_zh="用手将塑料小抽屉完全推合关闭",
                default_instruction_en="push the small plastic drawer completely closed",
                post_condition="塑料小抽屉已完全闭合无明显缝隙",
                max_chunks=12,
            ),
            StageSpec(
                stage_id="WIPE_STAIN",
                description="拿起方柄海绵擦贴紧桌面反复擦拭白板笔污渍直至目视无明显残留",
                default_instruction_zh="拿起方柄海绵擦贴紧桌面反复擦拭白板笔污渍",
                default_instruction_en="pick up the sponge eraser and wipe the whiteboard marker stain clean",
                post_condition="桌面污渍区域目视已无明显白板笔残留",
                fallback_stage="WIPE_STAIN",
                max_chunks=22,
            ),
            StageSpec(
                stage_id="RETURN_SPONGE",
                description="将方柄海绵擦放回原处并松开夹爪",
                default_instruction_zh="把方柄海绵擦放回原来的位置并松开夹爪",
                default_instruction_en="place the sponge eraser back to its original spot and release",
                post_condition="海绵擦已稳妥放回原位且机械臂松开抬离",
                max_chunks=10,
            ),
        ],
    )


def _d2_pharmacy(case_id: int) -> TaskSpec:
    return TaskSpec(
        demo_id="D2",
        name="智慧药房配药",
        k_value=3.3,
        case_id=case_id,
        goal_summary="识别处方标签并记忆滑轨储药抽屉内对应药瓶位置（防裁判挡板遮挡），取出正确药瓶旋开瓶盖放在置盖区，向金属滑盖分装药盒指定格倒出定量棕色木珠（多倒可夹出纠正），最后合上金属滑盖。",
        hard_rules=[
            "必须在遮挡前记录抽屉内各标签药瓶的左右/前后槽位到 world_memory",
            "必须取出处方标签对应的药瓶",
            "指定格内棕色木珠粒数必须准确（多倒允许夹出纠正）",
            "金属滑盖必须完全合上",
        ],
        distractors=["蓝色木珠（主办方相似颗粒）", "裁判遮挡板会挡住抽屉区域（不挡相机）"],
        stages=[
            StageSpec(
                stage_id="OPEN_AND_FETCH_BOTTLE",
                description="拉开滑轨储药抽屉，根据处方或已记录的 world_memory 槽位取出对应琥珀色药瓶放到工作区",
                default_instruction_zh="拉开储药抽屉并取出目标标签对应的琥珀色药瓶放到桌面",
                default_instruction_en="open the drawer and take out the target amber medicine bottle onto the table",
                post_condition="目标药瓶已稳定立在桌面操作区，抽屉区域无干涉",
                max_chunks=20,
            ),
            StageSpec(
                stage_id="UNSCREW_CAP",
                description="旋开药瓶瓶盖并将瓶盖放到置盖区标记处",
                default_instruction_zh="拧开药瓶的瓶盖并将瓶盖放到置盖区",
                default_instruction_en="unscrew the bottle cap and place the cap in the cap zone",
                post_condition="瓶盖已完全拧下并放置在置盖区，瓶口敞开",
                fallback_stage="UNSCREW_CAP",
                max_chunks=22,
            ),
            StageSpec(
                stage_id="DISPENSE_BEADS",
                description="倾斜药瓶向金属滑盖分装药盒指定格缓慢倒出规定粒数的棕色木珠（若多倒则夹出多余木珠）",
                default_instruction_zh="拿住药瓶向分装药盒指定格缓慢倒出棕色木珠",
                default_instruction_en="tilt the medicine bottle and slowly pour brown beads into the target compartment",
                post_condition="分装盒指定格内棕色木珠数量与处方要求一致，且药瓶已立放回桌面",
                fallback_stage="DISPENSE_BEADS",
                max_chunks=30,
            ),
            StageSpec(
                stage_id="CLOSE_PILLBOX",
                description="将金属滑盖分装药盒的滑盖完全推合关闭",
                default_instruction_zh="推合金属分装药盒的滑盖将其完全关上",
                default_instruction_en="slide the metal pillbox lid completely closed",
                post_condition="分装药盒金属滑盖已完全合拢",
                max_chunks=14,
            ),
        ],
    )


def _d3_grain_station(case_id: int) -> TaskSpec:
    return TaskSpec(
        demo_id="D3",
        name="谷物站：放碗、倒料、归位、清扫与双臂端盘",
        k_value=3.5,
        case_id=case_id,
        goal_summary="道具角色：白色方形小盒是主储料盒（内装棕色木珠），深棕色圆碗是配料碗，透明方形大罐是废料盒，双耳实木托盘初始位于灰色毛毡区域内（出餐托盘），米白色簸箕与灰色小扫帚是清扫工具。流程：先把深棕色圆碗放入实木托盘并放稳 → 再抓起装有棕色木珠的白色方形小盒将木珠全部倒入托盘内的深棕色圆碗 → 将倒空的白色方形小盒放回托盘外的桌面（不挡托盘提手即可）并松开 → 若桌面有散落木珠则用簸箕和扫帚扫入透明方形废料盒（无散落直接跳过）→ 最后双手端起实木托盘，平稳将其完全端出灰色毛毡区域外并稳妥放在非灰色桌面上（保持圆碗不翻倒）。",
        hard_rules=[
            "所有物体的位置与方位完全以当前三路实时画面为准，不预设左右或前后；首帧须在 world_memory 中记录各物体与灰色毛毡区域的初始位置",
            "单臂操作时按目标物体当前所在一侧就近选臂，避免跨托盘硬伸手；指令中只写动作与目标物体，不提闲置手臂或无关废料盒",
            "vla_instruction 必须用自然动词短句（抓起/放到/倒入/倒扣/扫进/端起），严禁写“爪尖移到某沿正上方”等几何描述",
            "透明方形大罐是废料盒，倒料阶段勿触碰；主料木珠在白色方形小盒内",
            "归位阶段（RETURN_BOX）宽松验收：只要倒空的白色方形小盒已离开实木托盘、稳稳放在托盘外侧桌面上、夹爪已松开且不阻挡托盘两侧提手，即判定归位完成并立即推进，严禁为了对齐原始像素位置反复抓挪把盒子碰下桌边",
            "倒料防死磕上限：若圆碗内已落入大部分木珠、仅剩极少数(<=3颗)卡角且 retries_in_stage >= 3，先试一次“举高一点再倒扣”或小幅翻腕直控；若仍停滞，推进到 RETURN_BOX 以保住归位与双臂端盘分数",
            "若桌面无散落木珠，完成 RETURN_BOX 后直接跳过清扫进入 CARRY_TRAY",
            "双臂端盘（CARRY_TRAY）目标是将实木托盘整体平稳端出灰色毛毡区域外并稳妥放下；单次 run_vla 建议分段执行（max_chunks=10~14）观察水平度，防止大幅倾斜导致盘内深棕色圆碗滑出或翻倒",
        ],
        distractors=["透明方形废料盒（单臂搬碗与倒料阶段勿触碰）", "主办方相似物与 Case 6 换桌垫"],
        stages=[
            StageSpec(
                stage_id="MOVE_BOWL_TO_TRAY",
                description="就近用单臂抓起深棕色圆碗，平稳放到实木托盘内并松开夹爪",
                default_instruction_zh="抓起深棕色圆碗放到木托盘里",
                default_instruction_en="pick up the dark brown bowl and place it inside the wooden tray",
                post_condition="深棕色圆碗已直立稳放在实木托盘内，夹爪已松开并离开碗沿",
                active_arm="both",
                fallback_stage="MOVE_BOWL_TO_TRAY",
                max_chunks=16,
            ),
            StageSpec(
                stage_id="POUR_GRAIN",
                description="就近用单臂抓起装满棕色木珠的白色方形小盒，移到实木托盘内的深棕色圆碗上方倾斜倒空所有棕色木珠；若绝大部分已入碗且多次重试仍因腕限位卡住最后 1-3 颗，可用小幅直控翻腕或直接进入 RETURN_BOX",
                default_instruction_zh="抓起装着木珠的白色小方盒把木珠倒入深棕色圆碗",
                default_instruction_en="pick up the white square box with brown beads and pour all beads into the dark brown bowl",
                post_condition="白色方形小盒内的棕色木珠已全部（或绝大部分且无余珠可继续倒出）倒入深棕色圆碗内",
                active_arm="both",
                fallback_stage="POUR_GRAIN",
                max_chunks=16,
            ),
            StageSpec(
                stage_id="RETURN_BOX",
                description="将倒空的白色方形小盒放回托盘外侧任意空位桌面并松开夹爪（只要已离开托盘、放稳在桌面上且不挡托盘提手即算完成，禁止反复精调原位以免碰落桌边）",
                default_instruction_zh="把空的白色小方盒放回托盘旁边的桌面并松开夹爪",
                default_instruction_en="place the empty white square box onto the table outside the tray and release",
                post_condition="空白色方形小盒已稳稳放在托盘外侧桌面上（不挡提手即可，不要求严格重合原像素），夹爪已松开离开且托盘内只有装满木珠的深棕色圆碗",
                active_arm="both",
                fallback_stage="RETURN_BOX",
                max_chunks=12,
            ),
            StageSpec(
                stage_id="SWEEP_AND_DUMP",
                description="仅当桌面有散落木珠时用双臂分别持米白色簸箕与灰色小扫帚，将散落木珠扫入簸箕再倒进透明方形废料盒；若桌面无散落木珠请直接跳过进入 CARRY_TRAY",
                default_instruction_zh="一手拿米白色簸箕贴桌面，一手拿小扫帚把桌面散落木珠扫进簸箕倒进透明废料盒",
                default_instruction_en="hold the dustpan flat on the table and sweep scattered brown beads into it with the broom then dump into the clear waste box",
                post_condition="桌面已无散落木珠，扫帚和簸箕已放回桌面",
                active_arm="both",
                fallback_stage="SWEEP_AND_DUMP",
                max_chunks=24,
            ),
            StageSpec(
                stage_id="CARRY_TRAY",
                description="用双臂握住双耳实木托盘两侧提手，保持水平平稳端起托盘，将其完全端出灰色毛毡区域外并稳妥放在非灰色桌面上（切勿大幅倾斜，确保盘内圆碗不翻倒不滑出）",
                default_instruction_zh="双手抓住木托盘两侧提手平稳端出灰色毛毡放到旁边桌面",
                default_instruction_en="grasp both handles of the wooden tray with both hands, lift levelly out of the gray felt zone, and place gently on the table outside",
                post_condition="实木托盘已完全移出灰色毛毡区域并稳妥放在非灰色桌面上，盘内盛满木珠的深棕色圆碗直立未翻倒且双爪已松开离开",
                active_arm="both",
                max_chunks=16,
            ),
        ],
    )


def _d4_hanoi(case_id: int) -> TaskSpec:
    return TaskSpec(
        demo_id="D4",
        name="汉诺塔套柱装配",
        k_value=3.8,
        case_id=case_id,
        goal_summary="官方任务指令（原文）：把 A 柱的圆盘移到 C 柱。 含义：将三柱 POM 底座上 A 柱的阶梯圆盘（盘径 7/9.5/12cm，编号 1=小、2=中、3=大）按汉诺塔规则全部套入 C 柱。",
        hard_rules=[
            "官方指令中的 A/B/C 是三根立柱的编号：若底座上有 A/B/C 文字标记，以标记为准；若没有标记，按从左到右 A=left、B=middle、C=right 处理，并在首轮 update_memory 记录该映射；solve_hanoi 的 target_peg 即 C 柱对应的位置",
            "每次只能移动一个圆盘",
            "严禁大盘压在小盘上（违规一次扣 1 分），所有移动必须服从本地确定性求解器 solve_hanoi_next_move",
            "每个圆盘必须完全套进立柱并落到下层圆盘或底座上",
        ],
        distractors=["孔径更小的圆盘（主办方相似物，对准精度要求更高）", "Case 5 可能有盘被人为移动，需每步刷新三柱盘序"],
        stages=[
            StageSpec(
                stage_id="HANOI_STEP",
                description="由确定性求解器计算当前最优合法一步，抓取源立柱顶部圆盘、对准目标立柱中心孔并完全套落",
                default_instruction_zh="抓起源立柱最上面的目标圆盘，对准目标立柱中心孔套进去放下",
                default_instruction_en="pick up the top disc on the source pillar, align its center hole, and slide it onto the target pillar",
                post_condition="当前规划移动的圆盘已完全套入目标立柱并落稳，且夹爪松开抬起",
                fallback_stage="HANOI_STEP",
                max_chunks=24,
                rule_hook="hanoi_solver",
            ),
        ],
    )


def _d5_chemistry(case_id: int) -> TaskSpec:
    return TaskSpec(
        demo_id="D5",
        name="化学显色实验：旋盖取药、窄口倒液与旋钮控温",
        k_value=4.0,
        case_id=case_id,
        goal_summary="通过瓶身文字标签识别正确试剂瓶（避开红盖食盐瓶干扰），旋盖向锥形瓶加样漏斗倒入白色固体粉末，用 100mL 鹰嘴量杯向窄口锥形瓶缓慢倒空指示液（防洒漏），将双旋钮加热台旋钮转至指定刻度，最后两旋钮归零（默认不通电、不考变色）。",
        hard_rules=[
            "必须通过瓶身文字标签区分红盖小苏打与红盖食盐瓶，严禁只凭瓶盖颜色抓取",
            "倒药后锥形瓶底必须可见白色固体",
            "倒液时量杯必须倒空且尽量零液滴洒漏（洒漏 <=1mL 仅记一半）",
            "旋钮指针必须在指定刻度 +-1 格，任务结束前两个旋钮必须全部回零",
        ],
        distractors=["红盖食盐瓶（主办方高危相似物，与红盖小苏打外观高度相似）"],
        stages=[
            StageSpec(
                stage_id="UNSCREW_AND_POUR_POWDER",
                description="识别文字标签确认目标试剂瓶，旋开瓶盖并经漏斗向 50mL 锥形瓶倒入白色固体粉末，随后放下试剂瓶",
                default_instruction_zh="拧开小苏打试剂瓶瓶盖，经漏斗向锥形瓶倒入白色粉末，然后放回试剂瓶",
                default_instruction_en="unscrew the baking soda bottle cap, pour white powder through the funnel into the flask, and set the bottle down",
                post_condition="锥形瓶底部可见白色固体粉末，试剂瓶已放稳在桌面",
                fallback_stage="UNSCREW_AND_POUR_POWDER",
                max_chunks=26,
            ),
            StageSpec(
                stage_id="POUR_INDICATOR_LIQUID",
                description="拿起 100mL 鹰嘴量杯对准锥形瓶口/漏斗缓慢倒空酚酞指示液，避免瓶外与桌面洒漏，然后放下量杯",
                default_instruction_zh="拿起鹰嘴量杯对准锥形瓶口缓慢倒空液体，避免洒漏，然后放回量杯",
                default_instruction_en="pick up the spouted beaker, slowly pour all indicator liquid into the narrow-neck flask without spilling, and put the beaker down",
                post_condition="量杯已基本倒空并放回桌面，锥形瓶内可见液体且未翻倒",
                fallback_stage="POUR_INDICATOR_LIQUID",
                max_chunks=26,
            ),
            StageSpec(
                stage_id="SET_KNOBS",
                description="旋转磁力搅拌加热台旋钮至任务要求的指定刻度（误差 +-1 格以内）",
                default_instruction_zh="将加热台旋钮旋转到指定刻度位置",
                default_instruction_en="turn the hotplate knob to the specified dial mark",
                post_condition="加热台指定旋钮指针已对准目标刻度 +-1 格",
                fallback_stage="SET_KNOBS",
                max_chunks=18,
            ),
            StageSpec(
                stage_id="RESET_KNOBS_ZERO",
                description="将加热台两个旋钮全部旋转归零（0 刻度）",
                default_instruction_zh="将加热台上的两个旋钮全部旋转回到 0 刻度",
                default_instruction_en="turn both knobs on the hotplate back to zero",
                post_condition="加热台两个旋钮指针均已归零且机械臂撤离",
                max_chunks=16,
            ),
        ],
    )

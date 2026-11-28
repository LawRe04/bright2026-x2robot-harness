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
    common_grounding_rules = [
        "所有物体的外观、位置及区域方位（储料罐、托盘与配料碗、工具区、废料盒、胶带框出餐区、散落木珠）完全以当前三路实时画面为准，严禁预设左右或前后坐标（Case 4 及 B 榜会翻转或重排布局）；首帧先在 update_memory 中记录当前布局",
        "单臂操作时按目标物体当前所在一侧就近选臂，避免跨桌或跨托盘硬伸手；必要时可用 freeze_arm 锁住闲置手臂",
        "若本轮允许调用 run_vla，优先使用自然动词短句（抓起/倒入/倒扣/放回/推扫/端起），严禁在 VLA 指令里写“爪尖移到某沿正上方”等几何描述；若本轮禁用 run_vla 或 VLA 卡停，则使用直控动作配合 inspect_depth 闭环视觉伺服完成",
    ]
    pour_rules = [
        "倒料判分标准：配料碗内棕色木珠至少铺满碗底；倒料防死磕：若碗内已铺满且仅剩极少数(<=3颗)卡角重试仍无法倒出，先试一次举高再倒扣或小幅直控翻腕，若仍倒不出即直接进入罐子放回阶段",
        "放回罐子宽松验收：只要倒空的储料罐稳稳放回托盘外侧桌面、不碰翻配料碗、不阻挡双耳托盘提手且夹爪已松开离开，即判定放回完成，严禁为了对齐原始像素反复抓挪碰倒罐子或碗",
    ]
    label_rule = (
        "双储料罐（12×12×12.5cm，均装棕色木珠）外观相同，必须先调用 crop_zoom 放大读取两罐罐身标签文字（可可 vs 燕麦），确认目标罐位置并写入 update_memory 后再伸手抓取，严禁凭位置猜测或盲抓"
    )
    sweep_rule = (
        "清扫判分标准：一手持平口簸箕紧贴桌面、一手持小扫帚将目标棕色木珠推扫进簸箕，再倒入废料盒并将扫帚和簸箕放回工具区；确认废料盒位置后再倾倒，避免倒在盒外"
    )
    carry_rule = (
        "双臂端盘出餐判分标准：双臂握住双耳实木托盘两侧提手，保持水平平稳端至当前画面中的胶带框出餐区内并稳妥放下，确保托盘整体位于出餐框内、配料碗直立未翻倒且双爪已松开离开"
    )

    if case_id == 1:
        return TaskSpec(
            demo_id="D3",
            name="谷物站 Case1（基础完成）：把可可颗粒倒进配料碗，罐子放回",
            k_value=3.5,
            case_id=case_id,
            goal_summary=(
                "官方任务指令（原文）：把可可颗粒倒进配料碗，罐子放回。"
                " 场景：桌上放置 1 个装棕色木珠的方形储料罐（12×12×12.5cm，标签：可可），配料碗放在双耳实木托盘上，另有扫帚/簸箕、废料盒与胶带框出餐区（所有位置以当前实时画面为准）。"
                " 本 Case 只需倒料并放回罐子，不需要清扫或端盘。"
                " 打分标准：抓起储料罐 3 分；倒料入碗 4 分；罐子放回 3 分（合计 10 分）。"
            ),
            hard_rules=[
                *common_grounding_rules,
                *pour_rules,
                "本 Case 不需要清扫桌面，也不需要端托盘出餐；完成倒料与罐子放回后立即调用 finish_task",
            ],
            distractors=["桌面其他工具与容器（扫帚、簸箕、废料盒，本 Case 勿触碰）"],
            stages=[
                StageSpec(
                    stage_id="POUR_COCOA",
                    description="就近用单臂抓起装有可可木珠的方形储料罐，移到托盘上的配料碗上方倾斜倒料，使碗内木珠至少铺满碗底",
                    default_instruction_zh="抓起装有可可颗粒的储料罐把木珠倒进配料碗",
                    default_instruction_en="pick up the cocoa storage jar and pour brown beads into the ingredient bowl",
                    post_condition="储料罐内的可可棕色木珠已倒入配料碗内（至少铺满碗底），配料碗未翻倒",
                    active_arm="both",
                    fallback_stage="POUR_COCOA",
                    max_chunks=16,
                ),
                StageSpec(
                    stage_id="RETURN_CONTAINER",
                    description="将倒空的储料罐平稳放回桌面并松开夹爪离开（不碰翻配料碗与托盘即可，不要反复精调原位）",
                    default_instruction_zh="把空储料罐放回桌面并松开夹爪",
                    default_instruction_en="place the empty storage jar back onto the table and release",
                    post_condition="倒空的储料罐已稳稳放回桌面，配料碗内盛有可可木珠且未翻倒，夹爪已松开离开",
                    active_arm="both",
                    fallback_stage="RETURN_CONTAINER",
                    max_chunks=12,
                ),
            ],
        )

    if case_id == 2:
        return TaskSpec(
            demo_id="D3",
            name="谷物站 Case2（属性识别）：点单燕麦，倒进配料碗，罐子放回",
            k_value=3.5,
            case_id=case_id,
            goal_summary=(
                "官方任务指令（原文）：点单：燕麦。倒进配料碗，罐子放回。"
                " 场景：桌上放置 2 个方形储料罐（12×12×12.5cm，均装棕色木珠，标签分别为“可可”和“燕麦”），配料碗放在双耳实木托盘上，另有扫帚/簸箕、废料盒与胶带框出餐区（所有位置以当前实时画面为准）。"
                " 必须先通过标签识别选出“燕麦”罐倒料并放回，全程不得移动“可可”罐；本 Case 不需要清扫或端盘。"
                " 打分标准：选对燕麦罐 3 分；倒料入碗 4 分；可可罐未被移动 1.5 分；罐子放回 1.5 分（合计 10 分）。"
            ),
            hard_rules=[
                *common_grounding_rules,
                label_rule,
                "严禁触碰、推挤或移动“可可”储料罐（可可罐未被移动独立占 1.5 分）",
                *pour_rules,
                "本 Case 不需要清扫桌面，也不需要端托盘出餐；确认燕麦罐放回且可可罐未移动后立即调用 finish_task",
            ],
            distractors=[
                "“可可”储料罐（干扰罐，严禁移动，未移动占 1.5 分）",
                "桌面扫帚、簸箕与废料盒（本 Case 勿触碰）",
            ],
            stages=[
                StageSpec(
                    stage_id="IDENTIFY_AND_POUR_OATS",
                    description="先用 crop_zoom 放大读取两罐标签确认“燕麦”罐位置，避开“可可”罐，就近单臂抓起燕麦罐移至配料碗上方倒料（碗内木珠至少铺满碗底）",
                    default_instruction_zh="确认燕麦标签储料罐后抓起燕麦罐把木珠倒进配料碗",
                    default_instruction_en="identify the oat-labeled jar, pick it up without moving the cocoa jar, and pour beads into the ingredient bowl",
                    post_condition="已选对燕麦罐并将棕色木珠倒入配料碗（至少铺满碗底），可可罐未被移动",
                    active_arm="both",
                    fallback_stage="IDENTIFY_AND_POUR_OATS",
                    max_chunks=18,
                ),
                StageSpec(
                    stage_id="RETURN_CONTAINER",
                    description="将倒空的燕麦罐平稳放回桌面并松开夹爪离开，全程确保可可罐未被移动且配料碗未翻倒",
                    default_instruction_zh="把空燕麦罐放回桌面并松开夹爪",
                    default_instruction_en="place the empty oat jar back onto the table and release without disturbing the cocoa jar",
                    post_condition="空燕麦罐已稳稳放回桌面，可可罐留在原位未被移动，配料碗内盛有木珠且未翻倒，夹爪已松开",
                    active_arm="both",
                    fallback_stage="RETURN_CONTAINER",
                    max_chunks=12,
                ),
            ],
        )

    if case_id == 3:
        return TaskSpec(
            demo_id="D3",
            name="谷物站 Case3（扫地与出餐）：扫净木珠倒进废料盒，再把托盘端到出餐区",
            k_value=3.5,
            case_id=case_id,
            goal_summary=(
                "官方任务指令（原文）：把桌上的木珠扫进簸箕倒进废料盒，再把托盘端到出餐区。"
                " 场景：桌上有 2 个储料罐（可可、燕麦）、放在双耳托盘上的配料碗、工具区的扫帚与簸箕、废料盒、胶带框出餐区，以及桌面散落的 6 颗棕色木珠（所有位置以当前实时画面为准）。"
                " 本 Case 不倒料（勿动储料罐），只需将 6 颗散落木珠扫进簸箕倒入废料盒、放回扫帚与簸箕，最后双臂将托盘平稳端入胶带框出餐区。"
                " 打分标准：簸箕贴桌、扫帚推扫 2 分；6 颗全部扫净（每颗 0.5）3 分；倒进废料盒、工具放回 2 分；双臂端盘到出餐区 3 分（合计 10 分）。"
            ),
            hard_rules=[
                *common_grounding_rules,
                "本 Case 不需要倒料，严禁触碰或移动储料罐",
                sweep_rule,
                "扫完倒进废料盒后必须将扫帚和簸箕放回工具区（倒进废料盒与工具放回合占 2 分），放回后松开夹爪再端托盘",
                carry_rule,
            ],
            distractors=["可可与燕麦储料罐（本 Case 无需倒料，勿触碰）"],
            stages=[
                StageSpec(
                    stage_id="SWEEP_AND_DUMP",
                    description="双臂配合（一手持平口簸箕贴紧桌面、一手持小扫帚推扫），将桌面全部 6 颗散落棕色木珠扫进簸箕并倒入废料盒",
                    default_instruction_zh="一手拿簸箕贴紧桌面，一手拿小扫帚把桌上的散落木珠全部扫进簸箕并倒进废料盒",
                    default_instruction_en="hold the dustpan flat against the table and sweep all scattered brown beads into it with the broom, then dump them into the waste box",
                    post_condition="桌面散落的 6 颗棕色木珠已全部扫净并倒入废料盒",
                    active_arm="both",
                    fallback_stage="SWEEP_AND_DUMP",
                    max_chunks=26,
                ),
                StageSpec(
                    stage_id="RETURN_TOOLS",
                    description="将扫帚和簸箕平稳放回桌面工具区并松开夹爪，确保不遮挡托盘提手或出餐区",
                    default_instruction_zh="把扫帚和簸箕放回桌面工具区并松开夹爪",
                    default_instruction_en="return the broom and dustpan to the tool zone on the table and release",
                    post_condition="扫帚和簸箕已放回工具区且双爪松开离开",
                    active_arm="both",
                    fallback_stage="RETURN_TOOLS",
                    max_chunks=14,
                ),
                StageSpec(
                    stage_id="CARRY_TRAY",
                    description="双臂握住双耳实木托盘两侧提手，保持水平平稳端至胶带框出餐区内放下，确保托盘整体在框内、配料碗未翻倒",
                    default_instruction_zh="双手抓住双耳木托盘两侧提手平稳端到胶带框出餐区内放下",
                    default_instruction_en="grasp both handles of the wooden tray with both hands, carry it levelly into the taped serving zone, and set it down",
                    post_condition="实木托盘整体已稳妥放入胶带框出餐区内，配料碗直立未翻倒，双爪已松开离开",
                    active_arm="both",
                    fallback_stage="CARRY_TRAY",
                    max_chunks=18,
                ),
            ],
        )

    if case_id == 4:
        return TaskSpec(
            demo_id="D3",
            name="谷物站 Case4（加难与位置泛化）：点单可可，倒料，扫净桌面，端盘出餐",
            k_value=3.5,
            case_id=case_id,
            goal_summary=(
                "官方任务指令（原文）：点单：可可。倒料，扫净桌面，端盘出餐。"
                " 场景（布局已翻转/泛化）：桌上有 2 个储料罐（可可、燕麦）、放在双耳托盘上的配料碗、扫帚与簸箕、废料盒、胶带框出餐区，且桌面两处散落共 8 颗棕色木珠（所有区域方位已发生变化，完全以当前实时画面定位）。"
                " 完整流程：识别并选对可可罐倒料入碗 → 放回可可罐 → 扫净两处共 8 颗散落木珠并倒入废料盒、放下工具 → 双臂端盘到胶带框出餐区。"
                " 打分标准：选对可可罐倒料 2 分；8 颗全部扫净（每颗 0.5）4 分；倒进废料盒 1 分；双臂端盘到出餐区 3 分（合计 10 分）。"
            ),
            hard_rules=[
                *common_grounding_rules,
                "位置泛化重点：本 Case 储料罐、工具区、出餐区胶带框与废料盒位置相对基础布局已翻转或变化，每步均以实时画面重新确认方向，绝不可沿用固定左右习惯",
                label_rule,
                *pour_rules,
                sweep_rule,
                "桌面散落共 8 颗棕色木珠且分布在两处区域，必须清扫两处全部木珠（每颗 0.5 分，共 4 分），倒进废料盒后放下工具再端盘",
                carry_rule,
            ],
            distractors=["“燕麦”储料罐（非点单罐，勿误倒）"],
            stages=[
                StageSpec(
                    stage_id="IDENTIFY_AND_POUR_COCOA",
                    description="按实时画面定位两罐并用 crop_zoom 读取标签确认“可可”罐，就近单臂抓起可可罐向托盘上的配料碗倒料（碗内木珠至少铺满碗底）",
                    default_instruction_zh="确认可可标签储料罐后抓起可可罐把木珠倒进配料碗",
                    default_instruction_en="identify the cocoa-labeled jar, pick it up, and pour brown beads into the ingredient bowl",
                    post_condition="已选对可可罐并将棕色木珠倒入配料碗（至少铺满碗底）",
                    active_arm="both",
                    fallback_stage="IDENTIFY_AND_POUR_COCOA",
                    max_chunks=18,
                ),
                StageSpec(
                    stage_id="RETURN_CONTAINER",
                    description="将倒空的可可罐平稳放回托盘外桌面并松开夹爪，确保不阻挡双耳托盘提手及清扫路径",
                    default_instruction_zh="把空可可罐放回托盘外侧桌面并松开夹爪",
                    default_instruction_en="place the empty cocoa jar back on the table outside the tray and release",
                    post_condition="空可可罐已放稳在托盘外桌面且夹爪已松开，不挡托盘提手",
                    active_arm="both",
                    fallback_stage="RETURN_CONTAINER",
                    max_chunks=12,
                ),
                StageSpec(
                    stage_id="SWEEP_AND_DUMP",
                    description="按实时画面定位工具区与桌面两处散落木珠，双臂持簸箕贴桌、扫帚推扫，将两处共 8 颗棕色木珠全部扫入簸箕、倒入废料盒并放下工具",
                    default_instruction_zh="一手拿簸箕贴紧桌面，一手拿小扫帚把桌面两处散落的木珠全部扫进簸箕倒进废料盒并放下工具",
                    default_instruction_en="hold the dustpan flat on the table and sweep all scattered brown beads from both clusters into it, dump into the waste box, and set the tools down",
                    post_condition="桌面两处共 8 颗散落棕色木珠已全部扫净并倒入废料盒，扫帚和簸箕已放回桌面并松开夹爪",
                    active_arm="both",
                    fallback_stage="SWEEP_AND_DUMP",
                    max_chunks=32,
                ),
                StageSpec(
                    stage_id="CARRY_TRAY",
                    description="按实时画面确认胶带框出餐区方位，双臂握住双耳实木托盘两侧提手，平稳端至胶带框出餐区内放下，确保托盘整体在框内、碗未翻倒",
                    default_instruction_zh="双手抓住双耳木托盘两侧提手平稳端到胶带框出餐区内放下",
                    default_instruction_en="grasp both handles of the wooden tray with both hands, carry it levelly into the taped serving zone, and set it down",
                    post_condition="实木托盘整体已稳妥放入胶带框出餐区内，配料碗盛有木珠且直立未翻倒，双爪已松开离开",
                    active_arm="both",
                    fallback_stage="CARRY_TRAY",
                    max_chunks=18,
                ),
            ],
        )

    if case_id == 5:
        return TaskSpec(
            demo_id="D3",
            name="谷物站 Case5（人为干扰）：点单燕麦，倒料，扫净桌面，端盘出餐",
            k_value=3.5,
            case_id=case_id,
            goal_summary=(
                "官方任务指令（原文）：点单：燕麦。倒料，扫净桌面，端盘出餐。"
                " 场景：桌上有 2 个储料罐（可可、燕麦）、放在双耳托盘上的配料碗、扫帚与簸箕、废料盒、胶带框出餐区，初始桌面散落 6 颗棕色木珠（所有位置以当前实时画面为准）。"
                " 人为干扰机制：扫完第一轮、簸箕倒空并放下工具后，裁判会再向桌面撒 3 颗棕色木珠；必须主动复检发现新撒木珠并完成第二轮清扫，确认全桌洁净后再双臂端盘出餐。"
                " 打分标准：倒料 2 分；第一轮扫净 2 分；发现新撒的木珠并扫净 3 分；双臂端盘到出餐区 3 分（合计 10 分）。"
            ),
            hard_rules=[
                *common_grounding_rules,
                label_rule,
                *pour_rules,
                sweep_rule,
                "人为干扰强制复检：第一轮扫净 6 颗木珠、倒入废料盒并放下扫帚与簸箕后，严禁直接端盘！必须先主动调用 observe（必要时 crop_zoom）全面检查桌面，发现裁判新撒的 3 颗木珠后再次拿起簸箕和扫帚全部扫净并倒入废料盒、放下工具（该项占 3 分）",
                carry_rule,
            ],
            distractors=[
                "“可可”储料罐（非点单罐，勿误倒）",
                "第一轮扫完放下工具后裁判追加撒落的 3 颗棕色木珠（必须复检发现并扫净）",
            ],
            stages=[
                StageSpec(
                    stage_id="IDENTIFY_AND_POUR_OATS",
                    description="先用 crop_zoom 读取两罐标签确认“燕麦”罐，就近单臂抓起燕麦罐向托盘上的配料碗倒料（碗内木珠至少铺满碗底）",
                    default_instruction_zh="确认燕麦标签储料罐后抓起燕麦罐把木珠倒进配料碗",
                    default_instruction_en="identify the oat-labeled jar, pick it up, and pour brown beads into the ingredient bowl",
                    post_condition="已选对燕麦罐并将棕色木珠倒入配料碗（至少铺满碗底）",
                    active_arm="both",
                    fallback_stage="IDENTIFY_AND_POUR_OATS",
                    max_chunks=18,
                ),
                StageSpec(
                    stage_id="RETURN_CONTAINER",
                    description="将倒空的燕麦罐平稳放回托盘外桌面并松开夹爪，确保不阻挡双耳托盘提手",
                    default_instruction_zh="把空燕麦罐放回托盘外侧桌面并松开夹爪",
                    default_instruction_en="place the empty oat jar back on the table outside the tray and release",
                    post_condition="空燕麦罐已放稳在托盘外桌面且夹爪已松开",
                    active_arm="both",
                    fallback_stage="RETURN_CONTAINER",
                    max_chunks=12,
                ),
                StageSpec(
                    stage_id="SWEEP_ROUND_1",
                    description="第一轮清扫：双臂持簸箕贴桌、扫帚推扫，将桌面初始散落的 6 颗棕色木珠全部扫入簸箕、倒入废料盒，并将扫帚和簸箕放回桌面松开夹爪",
                    default_instruction_zh="一手拿簸箕贴紧桌面，一手拿小扫帚把桌面散落木珠全部扫进簸箕倒进废料盒并放下工具",
                    default_instruction_en="sweep all initial scattered brown beads into the dustpan, dump them into the waste box, and put the tools down",
                    post_condition="第一轮 6 颗散落木珠已全部扫进废料盒，扫帚和簸箕已放回桌面并松开夹爪",
                    active_arm="both",
                    fallback_stage="SWEEP_ROUND_1",
                    max_chunks=26,
                ),
                StageSpec(
                    stage_id="REINSPECT_AND_SWEEP_DISTURBANCE",
                    description="放下工具后全面复检桌面，若发现裁判新撒落的棕色木珠（约 3 颗），再次持簸箕与扫帚将其全部扫入簸箕、倒入废料盒并放回工具，直至全桌确认无残留木珠",
                    default_instruction_zh="检查桌面新撒的木珠，再用簸箕和扫帚全部扫进废料盒并放下工具",
                    default_instruction_en="re-inspect the table for newly scattered brown beads, sweep all of them into the dustpan, dump into the waste box, and set the tools down",
                    post_condition="已复检桌面并将裁判新撒的木珠全部扫进废料盒，工具已放回桌面，当前桌面无任何残留散落木珠",
                    active_arm="both",
                    fallback_stage="REINSPECT_AND_SWEEP_DISTURBANCE",
                    max_chunks=24,
                ),
                StageSpec(
                    stage_id="CARRY_TRAY",
                    description="确认桌面无残留木珠后，双臂握住双耳实木托盘两侧提手，平稳端至胶带框出餐区内放下，确保托盘整体在框内、碗未翻倒",
                    default_instruction_zh="双手抓住双耳木托盘两侧提手平稳端到胶带框出餐区内放下",
                    default_instruction_en="grasp both handles of the wooden tray with both hands, carry it levelly into the taped serving zone, and set it down",
                    post_condition="实木托盘整体已稳妥放入胶带框出餐区内，配料碗盛有木珠且直立未翻倒，双爪已松开离开",
                    active_arm="both",
                    fallback_stage="CARRY_TRAY",
                    max_chunks=18,
                ),
            ],
        )

    if case_id == 6:
        return TaskSpec(
            demo_id="D3",
            name="谷物站 Case6（相似物与背景）：点单可可，倒料，扫净棕色木珠，端盘出餐（蓝色木珠不要扫）",
            k_value=3.5,
            case_id=case_id,
            goal_summary=(
                "官方任务指令（原文）：点单：可可。倒料，扫净棕色木珠，端盘出餐；蓝色木珠不要扫。"
                " 场景：桌面铺浅木纹桌垫；桌上有 2 个储料罐（可可、燕麦）、放在双耳托盘上的配料碗、扫帚与簸箕、废料盒、胶带框出餐区；"
                "桌面散落 6 颗棕色木珠，另有 1 颗蓝色木珠（店员遗落的标签珠，禁止扫走）（所有位置以当前实时画面为准）。"
                " 打分标准：倒料 2 分；棕色木珠扫净 3 分；蓝色木珠未被扫走 2 分；双臂端盘到出餐区 3 分（合计 10 分）。"
            ),
            hard_rules=[
                *common_grounding_rules,
                label_rule,
                *pour_rules,
                "背景与颜色辨识：桌面铺有浅木纹桌垫，与棕色木珠对比度降低，清扫前及清扫中必要时调用 crop_zoom 放大确认全部 6 颗棕色木珠与 1 颗蓝色木珠的位置",
                "高危干扰物禁扫：严禁将蓝色木珠扫进簸箕、碰落桌面或倒进废料盒（蓝色木珠未被扫走独立占 2 分）；规划推扫路线与放置簸箕时必须主动避让蓝色木珠",
                sweep_rule,
                carry_rule,
            ],
            distractors=[
                "1 颗蓝色木珠（店员遗落的标签珠，严禁扫走，保留在桌面占 2 分）",
                "浅木纹桌垫背景（降低棕色木珠视觉对比度）",
                "“燕麦”储料罐（非点单罐，勿误倒）",
            ],
            stages=[
                StageSpec(
                    stage_id="IDENTIFY_AND_POUR_COCOA",
                    description="先用 crop_zoom 读取两罐标签确认“可可”罐，就近单臂抓起可可罐向托盘上的配料碗倒料（碗内木珠至少铺满碗底）",
                    default_instruction_zh="确认可可标签储料罐后抓起可可罐把木珠倒进配料碗",
                    default_instruction_en="identify the cocoa-labeled jar, pick it up, and pour brown beads into the ingredient bowl",
                    post_condition="已选对可可罐并将棕色木珠倒入配料碗（至少铺满碗底）",
                    active_arm="both",
                    fallback_stage="IDENTIFY_AND_POUR_COCOA",
                    max_chunks=18,
                ),
                StageSpec(
                    stage_id="RETURN_CONTAINER",
                    description="将倒空的可可罐平稳放回托盘外桌面并松开夹爪，确保不阻挡双耳托盘提手",
                    default_instruction_zh="把空可可罐放回托盘外侧桌面并松开夹爪",
                    default_instruction_en="place the empty cocoa jar back on the table outside the tray and release",
                    post_condition="空可可罐已放稳在托盘外桌面且夹爪已松开",
                    active_arm="both",
                    fallback_stage="RETURN_CONTAINER",
                    max_chunks=12,
                ),
                StageSpec(
                    stage_id="SWEEP_BROWN_ONLY",
                    description="在浅木纹桌垫背景下仔细区分 6 颗棕色木珠与 1 颗蓝色木珠（必要时用 crop_zoom 确认），双臂持簸箕与扫帚仅将全部棕色木珠扫入簸箕并倒入废料盒，全程绕开蓝色木珠使其留在桌面，完成后放下工具",
                    default_instruction_zh="一手拿簸箕贴紧桌面，一手拿小扫帚只把棕色木珠扫进簸箕倒进废料盒，避开蓝色木珠不要扫，完成后放下工具",
                    default_instruction_en="sweep only the brown beads into the dustpan and dump them into the waste box while leaving the blue bead untouched on the table, then set the tools down",
                    post_condition="浅木纹桌垫上 6 颗棕色木珠已全部扫净并倒入废料盒，1 颗蓝色木珠完好留在桌面上未被扫走，扫帚和簸箕已放回桌面",
                    active_arm="both",
                    fallback_stage="SWEEP_BROWN_ONLY",
                    max_chunks=30,
                ),
                StageSpec(
                    stage_id="CARRY_TRAY",
                    description="确认棕色木珠全部扫净且蓝色木珠仍留在桌面后，双臂握住双耳实木托盘两侧提手，平稳端至胶带框出餐区内放下，确保托盘整体在框内、碗未翻倒",
                    default_instruction_zh="双手抓住双耳木托盘两侧提手平稳端到胶带框出餐区内放下",
                    default_instruction_en="grasp both handles of the wooden tray with both hands, carry it levelly into the taped serving zone, and set it down",
                    post_condition="实木托盘整体已稳妥放入胶带框出餐区内，配料碗盛有木珠且直立未翻倒，蓝色木珠仍在桌面，双爪已松开离开",
                    active_arm="both",
                    fallback_stage="CARRY_TRAY",
                    max_chunks=18,
                ),
            ],
        )

    raise ValueError(f"Unknown D3 case_id={case_id}. Expected an integer in 1..6.")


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
    if case_id == 1:
        return TaskSpec(
            demo_id="D5",
            name="化学显色实验 Case1：拧开小苏打瓶盖并把盖子放到置盖区",
            k_value=4.0,
            case_id=case_id,
            goal_summary="官方任务指令（原文）：拧开小苏打瓶盖，把盖子放到置盖区。 场景说明（已由操作员确认）：桌面上唯一的蓝盖透明瓶就是小苏打瓶，瓶身没有可读的文字标签，不要再等待文字确认；置盖区是桌面上的白色浅盘（瓶子与浅盘位置可能泛化变化，以当前实时画面定位为准）。把瓶盖完全拧下，放进白色浅盘，瓶口保持敞开。",
            hard_rules=[
                "目标瓶已由操作员确认：桌面上唯一的蓝盖透明瓶就是小苏打瓶，无需也无法读取文字标签，直接对它操作",
                "置盖区已由操作员确认：桌面上的白色浅盘（位置可能变化，以当前实时画面定位为准）；把拧下的瓶盖放进该浅盘内",
                "只操作这个瓶和它的盖子：不要碰试管架、加热台、锥形瓶/漏斗和其他物体",
                "瓶盖必须完全拧下（不是只拧松），放下后夹爪松开并撤离",
                "拧盖时瓶身必须保持稳定不倒：必要时用另一只手臂扶住瓶身，另一只手臂抓盖旋转",
            ],
            distractors=["桌面上其他非目标物体（试管架、加热台、锥形瓶）"],
            stages=[
                StageSpec(
                    stage_id="UNSCREW_AND_PLACE_CAP",
                    description="识别小苏打瓶，拧下瓶盖并把盖子放到置盖区",
                    default_instruction_zh="拧开小苏打瓶盖并把盖子放到置盖区",
                    default_instruction_en="unscrew the baking soda bottle cap and place the cap in the cap zone",
                    post_condition="小苏打瓶盖已完全拧下并放在置盖区，瓶口敞开，瓶身未倒，夹爪已松开",
                    max_chunks=30,
                )
            ],
        )
    return _d5_chemistry_full(case_id)


def _d5_chemistry_full(case_id: int) -> TaskSpec:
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

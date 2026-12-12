"""
仿真动画渲染模块。

本模块负责将仿真运行结果渲染为逐帧 GIF 动画。
核心功能：
  - _adaptive_layout()：根据敌方编队和任务数量自适应调整画布尺寸和右侧面板列数
  - render_simulation_frame()：渲染单帧态势图（含轨迹尾迹、分配连线、意图面板、事件日志）
  - save_simulation_animation()：将所有帧合成为 GIF 并保存最终帧 PNG

复用 visualization.py 中的颜色常量、字体和文本绘制辅助函数。
"""

from __future__ import annotations

from collections import defaultdict
from math import ceil, hypot
from pathlib import Path

from PIL import Image, ImageDraw

from .models import Intent, ResponseMode
from .simulation import BEHAVIOR_LABELS, SimulationFrame, SimulationResult
from .visualization import (
    BACKGROUND,
    GRID,
    IDLE,
    INTENT_COLORS,
    INTENT_LABELS,
    MODE_COLORS,
    MODE_LABELS,
    MUTED,
    PLOT_BACKGROUND,
    TEXT,
    _font,
    _text,
)


# 编队结局状态 → 中文标签
OUTCOME_LABELS = {
    "active": "活动",
    "neutralized": "已失能",
    "controlled": "已控制",
    "departed": "已撤离",
}


def _adaptive_layout(
    frame: SimulationFrame,
    requested_size: tuple[int, int] | None,
) -> tuple[tuple[int, int], int, int, int]:
    """自适应布局计算：根据当前帧内容动态确定画布尺寸和面板列数。

    算法思路：
      1. 统计敌方编队数量和任务数量，取较大值作为布局行数基准
      2. 列数自适应：item_count ≤ 4 → 1列，≤ 8 → 2列，其他 → 3列
      3. 根据每行编队卡片高度(92px)和任务行高度(42px)计算内容总高度
      4. 右侧面板宽度 = 列数 × 310 + 20px 间距
      5. 最终画布宽度 = 860(态势图) + 面板宽度，高度 = 62(头部) + 内容高度 + 24

    返回值:
        ((width, height), panel_width, panel_columns, panel_column_width)
        - width, height: 最终画布尺寸
        - panel_width: 右侧面板总宽度
        - panel_columns: 面板列数
        - panel_column_width: 单列宽度
    """
    item_count = max(len(frame.groups), len(frame.tasks), 1)
    panel_columns = min(3, max(1, ceil(item_count / 4)))
    group_rows = ceil(len(frame.groups) / panel_columns)
    task_rows = ceil(len(frame.tasks) / panel_columns)

    panel_column_width = 310
    panel_width = panel_columns * panel_column_width + 20
    content_height = (
        18
        + 30
        + group_rows * 92
        + 16
        + 30
        + max(1, task_rows) * 42
        + 88
    )
    required_width = 860 + panel_width
    required_height = 62 + content_height + 24
    base_width, base_height = requested_size or (1200, 900)
    return (
        (max(base_width, required_width), max(base_height, required_height)),
        panel_width,
        panel_columns,
        panel_column_width,
    )


def render_simulation_frame(
    frame: SimulationFrame,
    friendly_trails: dict[str, list[tuple[float, float]]] | None = None,
    enemy_trails: dict[str, list[tuple[float, float]]] | None = None,
    image_size: tuple[int, int] | None = None,
) -> Image.Image:
    """渲染单帧仿真态势图。

    布局与 visualization.py 的静态图类似，但增加以下仿真专属内容：
      - 轨迹尾迹：敌我双方过去 28 帧的位置连线
      - 敌机状态：活动三角 / 撤离标记 / 失能叉号
      - 在线意图识别面板（含 belief 概率、行为样式、驻留状态）
      - 当前任务分配面板
      - 最新事件日志框

    参数:
        frame: 仿真帧数据
        friendly_trails: 我方轨迹字典 {drone_id: [(x,y), ...]}
        enemy_trails: 敌方轨迹字典 {member_id: [(x,y), ...]}
        image_size: 可选的目标画布尺寸，None 时使用自适应布局
    """
    friendly_trails = friendly_trails or {}
    enemy_trails = enemy_trails or {}
    # ---- 第1步：自适应布局确定画布尺寸 ----
    image_size, panel_width, panel_columns, panel_column_width = _adaptive_layout(
        frame,
        image_size,
    )
    width, height = image_size
    image = Image.new("RGB", image_size, BACKGROUND)
    draw = ImageDraw.Draw(image)
    title_font = _font(26, bold=True)
    heading_font = _font(18, bold=True)
    body_font = _font(14)
    small_font = _font(12)

    # ---- 第2步：布局左右面板 ----
    margin = 24
    header_height = 62
    plot_box = (margin, header_height, width - panel_width - 36, height - margin)
    panel_box = (plot_box[2] + 12, header_height, width - margin, height - margin)
    draw.rounded_rectangle(plot_box, radius=13, fill=PLOT_BACKGROUND, outline="#d9e1ea", width=2)
    draw.rounded_rectangle(panel_box, radius=13, fill=PLOT_BACKGROUND, outline="#d9e1ea", width=2)
    # 标题：NvN 无人机闭环对抗仿真
    _text(
        draw,
        (margin, 17),
        f"{len(frame.friendly)}v{len(frame.enemy)} 无人机闭环对抗仿真",
        title_font,
    )
    # 右上角：时间戳
    _text(
        draw,
        (width - margin, 24),
        f"t = {frame.time:.1f} s",
        body_font,
        fill=MUTED,
        anchor="ra",
    )
    # 计算与显示双方最大速度
    friendly_speed = max(
        (hypot(drone.velocity[0], drone.velocity[1]) for drone in frame.friendly),
        default=0.0,
    )
    enemy_speed = max(
        (
            hypot(enemy.velocity[0], enemy.velocity[1])
            for enemy in frame.enemy
            if enemy.active
        ),
        default=0.0,
    )
    _text(
        draw,
        (width - margin, 45),
        f"我方 vmax={friendly_speed:.1f} m/s | 敌方 vmax={enemy_speed:.1f} m/s",
        small_font,
        fill=MUTED,
        anchor="ra",
    )

    # ---- 第3步：计算世界范围与坐标变换 ----
    # 收集所有活动实体的位置，计算覆盖范围
    active_positions = [
        state.position
        for state in (*frame.friendly, *frame.enemy)
        if getattr(state, "active", True)
    ]
    occupied_radius = max(
        (max(abs(position[0]), abs(position[1])) for position in active_positions),
        default=0.0,
    )
    # 世界坐标系以保护区原点 (0,0) 为中心，至少覆盖 ±world_limit 范围
    world_limit = max(
        1550.0,
        frame.departure_radius + 220.0,
        occupied_radius + 120.0,
    )
    left, top, right, bottom = plot_box
    inner = 24
    scale = min(
        (right - left - 2 * inner) / (2 * world_limit),
        (bottom - top - 2 * inner) / (2 * world_limit),
    )
    center_screen = ((left + right) / 2.0, (top + bottom) / 2.0)

    def to_screen(point):
        """世界坐标 → 屏幕坐标变换（以 (0,0) 为原点，y 轴翻转）。"""
        return (
            center_screen[0] + point[0] * scale,
            center_screen[1] - point[1] * scale,
        )

    # ---- 第4步：绘制网格线（500m 间距） ----
    for value in range(-1500, 1501, 500):
        x, _ = to_screen((float(value), 0.0))
        _, y = to_screen((0.0, float(value)))
        draw.line((x, top + 12, x, bottom - 12), fill=GRID, width=1)
        draw.line((left + 12, y, right - 12, y), fill=GRID, width=1)
        _text(draw, (x, bottom - 16), str(value), small_font, fill=MUTED, anchor="ms")

    # ---- 第5步：绘制保护区、警戒圈、撤离圈 ----
    protected_center = to_screen((0.0, 0.0))
    departure_radius = frame.departure_radius * scale
    warning_radius = frame.warning_radius * scale
    protected_radius = frame.protected_radius * scale
    # 撤离圈（最外层虚线圆弧，灰色）
    departure_box = (
        protected_center[0] - departure_radius,
        protected_center[1] - departure_radius,
        protected_center[0] + departure_radius,
        protected_center[1] + departure_radius,
    )
    for start_angle in range(0, 360, 12):
        draw.arc(
            departure_box,
            start=start_angle,
            end=start_angle + 7,
            fill="#6b7280",
            width=2,
        )
    # 警戒圈（橙色）
    draw.ellipse(
        (
            protected_center[0] - warning_radius,
            protected_center[1] - warning_radius,
            protected_center[0] + warning_radius,
            protected_center[1] + warning_radius,
        ),
        outline="#efb366",
        width=2,
    )
    # 保护区核心（红色填充）
    draw.ellipse(
        (
            protected_center[0] - protected_radius,
            protected_center[1] - protected_radius,
            protected_center[0] + protected_radius,
            protected_center[1] + protected_radius,
        ),
        fill="#ffe2e2",
        outline="#d64045",
        width=3,
    )
    _text(draw, protected_center, "保护区", small_font, fill="#a51c30", anchor="mm")
    _text(
        draw,
        (
            protected_center[0],
            protected_center[1] - departure_radius - 5,
        ),
        f"撤离圈 R={frame.departure_radius:.0f} m",
        small_font,
        fill="#6b7280",
        anchor="ms",
    )
    _text(
        draw,
        (
            protected_center[0],
            protected_center[1] - warning_radius + 15,
        ),
        f"警戒圈 R={frame.warning_radius:.0f} m",
        small_font,
        fill="#b56700",
        anchor="ms",
    )

    # ---- 第6步：绘制轨迹尾迹 ----
    # 先画敌方轨迹（浅红色），再画我方轨迹（任务颜色），取最近 28 个位置点连线
    group_by_id = {group.group_id: group for group in frame.groups}
    friendly_by_id = {drone.drone_id: drone for drone in frame.friendly}

    for trail in enemy_trails.values():
        points = [to_screen(point) for point in trail[-28:]]
        if len(points) >= 2:
            draw.line(points, fill="#e9a6a6", width=2)
    for drone_id, trail in friendly_trails.items():
        points = [to_screen(point) for point in trail[-28:]]
        if len(points) >= 2:
            drone = friendly_by_id.get(drone_id)
            color = MODE_COLORS.get(drone.mode, IDLE) if drone else IDLE
            draw.line(points, fill=color, width=2)

    # ---- 第7步：绘制分配连线 ----
    # 我方无人机到其目标编队的直线（实线，与静态图的虚线不同）
    for drone in frame.friendly:
        if drone.target_group_id is None:
            continue
        group = group_by_id.get(drone.target_group_id)
        if group is None or not group.active:
            continue
        start = to_screen(drone.position)
        end = to_screen(group.estimated_position)
        color = MODE_COLORS.get(drone.mode, IDLE)
        draw.line((start, end), fill=color, width=2)

    # ---- 第8步：绘制敌机标记 ----
    # 活动敌机 → 三角标记，撤离敌机 → 空心三角+撤字，失能敌机 → 叉号
    for enemy in frame.enemy:
        x, y = to_screen(enemy.position)
        group = group_by_id[enemy.group_id]
        color = INTENT_COLORS[group.true_intent]
        if enemy.active:
            draw.polygon(
                ((x, y - 7), (x - 7, y + 6), (x + 7, y + 6)),
                fill=color,
                outline="#7f1d1d",
            )
        elif group.outcome == "departed":
            draw.polygon(
                ((x, y - 7), (x - 7, y + 6), (x + 7, y + 6)),
                fill=PLOT_BACKGROUND,
                outline="#6b7280",
            )
            _text(draw, (x + 10, y), "撤", small_font, fill="#6b7280", anchor="lm")
        else:
            draw.line((x - 5, y - 5, x + 5, y + 5), fill=MUTED, width=2)
            draw.line((x - 5, y + 5, x + 5, y - 5), fill=MUTED, width=2)

    # ---- 第9步：绘制我方无人机 ----
    # 彩色圆点 + 编号，颜色表示当前任务模式
    for drone in frame.friendly:
        x, y = to_screen(drone.position)
        color = MODE_COLORS.get(drone.mode, IDLE)
        number = drone.drone_id.rsplit("-", 1)[-1]
        draw.ellipse((x - 10, y - 10, x + 10, y + 10), fill=color, outline="#ffffff", width=2)
        _text(draw, (x, y - 1), number, small_font, fill="#ffffff", anchor="mm")

    # ---- 第10步：右侧面板 —— 在线意图识别 ----
    # 多列布局：用 panel_columns 列分组显示编队卡片
    px1, py1, px2, py2 = panel_box
    cursor_y = py1 + 18
    _text(draw, (px1 + 16, cursor_y), "在线意图识别", heading_font)
    cursor_y += 32
    group_rows = max(1, ceil(len(frame.groups) / panel_columns))
    group_start_y = cursor_y
    for group_index, group in enumerate(frame.groups):
        # 计算当前编队在哪一列、哪一行
        column = group_index // group_rows
        row = group_index % group_rows
        column_left = px1 + 10 + column * panel_column_width
        column_right = column_left + panel_column_width - 10
        group_y = group_start_y + row * 92
        # 识别结果：belief 字典中概率最高的意图
        recognized = max(group.belief, key=group.belief.get)
        confidence = group.belief[recognized]
        _text(
            draw,
            (column_left + 8, group_y),
            group.group_id,
            body_font,
            fill=INTENT_COLORS[group.true_intent],
        )
        _text(
            draw,
            (column_right - 8, group_y),
            OUTCOME_LABELS[group.outcome],
            small_font,
            fill=MUTED,
            anchor="ra",
        )
        _text(
            draw,
            (column_left + 8, group_y + 21),
            f"识别: {INTENT_LABELS[recognized]} {confidence:.0%}",
            small_font,
            fill=INTENT_COLORS[recognized],
        )
        _text(
            draw,
            (column_right - 8, group_y + 21),
            f"真值: {INTENT_LABELS[group.true_intent]}",
            small_font,
            fill=TEXT,
            anchor="ra",
        )
        _text(
            draw,
            (column_left + 8, group_y + 40),
            f"样式: {BEHAVIOR_LABELS[group.behavior_style]}",
            small_font,
            fill=MUTED,
        )
        # 警戒区驻留状态：超时则升级响应模式
        if group.escalation_mode is not None:
            escalation_label = (
                "围捕"
                if group.escalation_mode == ResponseMode.CAPTURE
                else "打击"
            )
            dwell_text = f"驻留超时 → {escalation_label}"
            dwell_color = MODE_COLORS[group.escalation_mode]
        else:
            dwell_text = (
                f"警戒区驻留: {group.warning_dwell_time:.0f}/"
                f"{frame.max_warning_zone_dwell_time:.0f} s"
            )
            dwell_color = MUTED
        _text(
            draw,
            (column_left + 8, group_y + 58),
            dwell_text,
            small_font,
            fill=dwell_color,
        )
        # 四种意图的概率堆叠条
        bar_left, bar_right = column_left + 8, column_right - 8
        bar_y = group_y + 78
        draw.rounded_rectangle(
            (bar_left, bar_y, bar_right, bar_y + 8),
            radius=4,
            fill="#edf1f5",
        )
        segment_left = bar_left
        for intent in Intent:
            probability = group.belief.get(intent, 0.0)
            segment_right = segment_left + (bar_right - bar_left) * probability
            if segment_right > segment_left:
                draw.rectangle(
                    (segment_left, bar_y, segment_right, bar_y + 8),
                    fill=INTENT_COLORS[intent],
                )
            segment_left = segment_right
        # 列间分隔线
        if column > 0 and row == 0:
            separator_x = column_left - 5
            draw.line(
                (separator_x, group_start_y, separator_x, py2 - 100),
                fill="#edf1f5",
                width=1,
            )

    # ---- 第11步：右侧面板 —— 当前任务分配 ----
    # 分隔线后显示 active tasks 的分配详情
    cursor_y = group_start_y + group_rows * 92
    draw.line((px1 + 16, cursor_y, px2 - 16, cursor_y), fill="#d9e1ea", width=2)
    cursor_y += 15
    _text(draw, (px1 + 16, cursor_y), "当前任务分配", heading_font)
    cursor_y += 30
    if not frame.tasks:
        _text(draw, (px1 + 20, cursor_y), "无活动任务", body_font, fill=MUTED)
        cursor_y += 42
    sorted_tasks = sorted(frame.tasks, key=lambda item: item.group_id)
    task_rows = max(1, ceil(len(sorted_tasks) / panel_columns))
    task_start_y = cursor_y
    for task_index, task in enumerate(sorted_tasks):
        column = task_index // task_rows
        row = task_index % task_rows
        column_left = px1 + 10 + column * panel_column_width
        column_right = column_left + panel_column_width - 10
        task_y = task_start_y + row * 42
        color = MODE_COLORS[task.mode]
        drones = ",".join(item.replace("UAV-", "") for item in task.assigned_drone_ids)
        _text(
            draw,
            (column_left + 8, task_y),
            f"{MODE_LABELS[task.mode]} → {task.group_id}",
            small_font,
            fill=color,
        )
        _text(
            draw,
            (column_right - 8, task_y),
            f"{len(task.assigned_drone_ids)}/{task.minimum_agents}",
            small_font,
            fill=TEXT,
            anchor="ra",
        )
        _text(
            draw,
            (column_left + 12, task_y + 19),
            f"UAV: {drones or '未满足'}",
            small_font,
            fill=MUTED,
        )

    # ---- 第12步：最新事件日志 ----
    # 底部浅色圆角框，显示当前帧的事件描述（超过36字符截断）
    cursor_y = task_start_y + task_rows * 42
    event_y = max(cursor_y + 8, py2 - 82)
    draw.rounded_rectangle(
        (px1 + 14, event_y, px2 - 14, py2 - 16),
        radius=8,
        fill="#f1f5f9",
    )
    _text(draw, (px1 + 24, event_y + 10), "最新事件", body_font, fill=MUTED)
    event_text = frame.event
    if len(event_text) > 36:
        event_text = event_text[:35] + "..."
    _text(draw, (px1 + 24, event_y + 34), event_text, body_font, fill=TEXT)
    return image


def save_simulation_animation(
    result: SimulationResult,
    output_path: str | Path,
    frame_duration_ms: int = 140,
) -> Path:
    """将仿真结果保存为 GIF 动画和最终帧 PNG。

    流程:
      1. 逐帧累积轨迹数据（我方和敌方的历史位置）
      2. 每帧调用 render_simulation_frame() 渲染
      3. 转换为调色板模式以压缩 GIF 体积
      4. 合成 GIF（循环播放，140ms/帧）
      5. 单独保存最后一帧为 PNG（方便静态查看）

    参数:
        result: 仿真结果容器（含帧列表）
        output_path: 输出 GIF 文件路径
        frame_duration_ms: 每帧持续时间（毫秒）
    """
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    # 轨迹缓冲区：每个实体的历史位置列表
    friendly_trails: dict[str, list[tuple[float, float]]] = defaultdict(list)
    enemy_trails: dict[str, list[tuple[float, float]]] = defaultdict(list)
    rendered: list[Image.Image] = []

    for frame in result.frames:
        # 更新轨迹数据
        for drone in frame.friendly:
            friendly_trails[drone.drone_id].append(drone.position)
        for enemy in frame.enemy:
            if enemy.active:
                enemy_trails[enemy.member_id].append(enemy.position)
        # 渲染当前帧并转为调色板模式（减小 GIF 体积）
        image = render_simulation_frame(frame, friendly_trails, enemy_trails)
        rendered.append(image.convert("P", palette=Image.Palette.ADAPTIVE))

    if not rendered:
        raise ValueError("Simulation result contains no frames")
    # 保存 GIF 动画
    rendered[0].save(
        output,
        save_all=True,
        append_images=rendered[1:],
        duration=frame_duration_ms,
        loop=0,
        optimize=False,
        disposal=2,
    )
    # 单独保存最后一帧 PNG（方便静态预览）
    final_png = output.with_name(f"{output.stem}_final.png")
    render_simulation_frame(
        result.frames[-1],
        friendly_trails,
        enemy_trails,
    ).save(final_png)
    return output.resolve()

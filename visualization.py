"""
可视化模块 —— 静态态势图渲染。

本模块负责将无人机对抗态势与任务分配结果渲染为一张静态 PNG 图片。
渲染内容包括：
  - 坐标网格与保护目标（保护区/警戒区）
  - 敌方编队位置、速度矢量、意图标签
  - 我方无人机位置与分配连线（虚线）
  - 右侧面板：意图概率棒图、任务分配列表、图例

核心入口函数: render_allocation_scene()
"""

from __future__ import annotations

import argparse
from hashlib import md5
from math import atan2, cos, pi, sin
from pathlib import Path
from textwrap import wrap

from .engine import DynamicAllocationEngine
from .models import AllocationPlan, Intent, ResponseMode, TaskStatus

# ---- 尝试加载 Pillow 图像库 ----
try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError as exc:  # pragma: no cover - depends on local installation
    raise RuntimeError(
        "Visualization requires Pillow. Install with: "
        "pip install 'uav-task-allocation[visualization]'"
    ) from exc


# ============================================================
# 可视化常量配置：标签、颜色、字体、画布配色
# ============================================================

# 敌方意图 → 中文标签
INTENT_LABELS = {
    Intent.STRIKE: "突防打击",
    Intent.RECONNAISSANCE: "抵近侦察",
    Intent.DECOY: "佯攻诱骗",
    Intent.BLOCKING: "掩护阻滞",
}

# 响应模式 → 中文标签
MODE_LABELS = {
    ResponseMode.STRIKE: "打击",
    ResponseMode.TRACK: "跟踪",
    ResponseMode.CAPTURE: "围捕",
}

# 意图 → 颜色（红=打击，青=侦察，金=佯攻，紫=掩护）
INTENT_COLORS = {
    Intent.STRIKE: "#e74c3c",
    Intent.RECONNAISSANCE: "#00a8cc",
    Intent.DECOY: "#f5b942",
    Intent.BLOCKING: "#8e5bd9",
}

# 响应模式 → 颜色（橙=打击，蓝=跟踪，紫=围捕）
MODE_COLORS = {
    ResponseMode.STRIKE: "#ff6b35",
    ResponseMode.TRACK: "#168aad",
    ResponseMode.CAPTURE: "#7b2cbf",
}

# 画布背景色
BACKGROUND = "#f6f8fb"
# 绘图区域背景色
PLOT_BACKGROUND = "#ffffff"
# 网格线颜色
GRID = "#e8edf3"
# 正文文字颜色
TEXT = "#243447"
# 次要文字颜色
MUTED = "#6b7c93"
# 我方标识颜色
FRIENDLY = "#1769aa"
# 待命/空闲颜色
IDLE = "#9aa6b2"


# ============================================================
# 辅助绘图函数
# ============================================================

def _font(size: int, bold: bool = False):
    """加载指定字号的中文字体。

    依次尝试：微软雅黑 → 黑体 → Arial → Pillow 默认字体。
    Windows 下会优先匹配系统中的中文字体以保证中文正常渲染。
    """
    candidates = [
        Path("C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc"),
        Path("C:/Windows/Fonts/simhei.ttf"),
        Path("C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return ImageFont.truetype(str(candidate), size=size)
    return ImageFont.load_default()


def _text(draw, xy, text, font, fill=TEXT, anchor=None) -> None:
    """封装 Pillow 文本绘制，提供统一的默认颜色和锚点支持。"""
    draw.text(xy, text, font=font, fill=fill, anchor=anchor)


def _dashed_line(draw, points, fill, width=2, dash=10, gap=7) -> None:
    """绘制两点之间的虚线。

    算法：将线段按 (dash, gap) 长度交替分段绘制，直到覆盖整条线段。
    使用单位方向向量 (ux, uy) 逐步推进绘制位置。
    """
    (x1, y1), (x2, y2) = points
    dx, dy = x2 - x1, y2 - y1
    length = max(1.0, (dx * dx + dy * dy) ** 0.5)
    ux, uy = dx / length, dy / length
    distance = 0.0
    while distance < length:
        end = min(length, distance + dash)
        draw.line(
            (
                x1 + ux * distance,
                y1 + uy * distance,
                x1 + ux * end,
                y1 + uy * end,
            ),
            fill=fill,
            width=width,
        )
        distance += dash + gap


def _arrow(draw, start, end, fill, width=4) -> None:
    """绘制带箭头尖端的直线。

    从 start 到 end 画一条线，并在 end 端用两个分叉线段画出箭头尖角。
    箭头张开角度由 offset (±2.55 弧度) 控制。
    """
    draw.line((start, end), fill=fill, width=width)
    angle = atan2(end[1] - start[1], end[0] - start[0])
    head = 12
    for offset in (2.55, -2.55):
        point = (
            end[0] + head * cos(angle + offset),
            end[1] + head * sin(angle + offset),
        )
        draw.line((end, point), fill=fill, width=width)


def _member_offsets(group_id: str, size: int) -> list[tuple[float, float]]:
    """计算编队内各成员的散布偏移量。

    以编队中心为圆心，成员均匀分布在半径为 32-56 的圆上。
    每个编队的初始旋转角度由 group_id 的 MD5 散列值决定，
    确保不同编队不会重叠且每次渲染一致。
    """
    seed = int(md5(group_id.encode("utf-8")).hexdigest()[:6], 16)
    rotation = (seed % 360) * pi / 180.0
    if size <= 1:
        return [(0.0, 0.0)]
    radius = 32.0 + 3.0 * min(size, 8)
    return [
        (
            radius * cos(rotation + 2 * pi * index / size),
            radius * sin(rotation + 2 * pi * index / size),
        )
        for index in range(size)
    ]


def render_allocation_scene(
    engine: DynamicAllocationEngine,
    plan: AllocationPlan,
    output_path: str | Path,
    title: str = "8v8 无人机对抗态势与任务分配",
    image_size: tuple[int, int] = (1600, 980),
) -> Path:
    """渲染完整的对抗态势与任务分配静态图片。

    图片布局：左侧为俯视态势图（坐标网格+敌我位置），右侧为信息面板
    （意图识别 + 任务分配列表 + 图例）。

    渲染流程：
      1. 创建画布并计算左右两个面板的边界框
      2. 收集所有实体位置，计算世界坐标范围与世界→屏幕变换
      3. 绘制网格线、保护目标、警戒区
      4. 绘制分配连线（虚线）
      5. 绘制敌方编队（成员散布点 + 中心圆 + 速度箭头 + 信息标签）
      6. 绘制我方无人机（带编号的彩色圆点）
      7. 右侧面板：意图概率棒图
      8. 右侧面板：任务分配列表
      9. 右侧面板：图例
      10. 保存 PNG
    """
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    # ---- 第1步：创建画布和字体 ----
    width, height = image_size
    image = Image.new("RGB", image_size, BACKGROUND)
    draw = ImageDraw.Draw(image)
    title_font = _font(30, bold=True)
    heading_font = _font(21, bold=True)
    label_font = _font(17, bold=True)
    body_font = _font(15)
    small_font = _font(13)

    # ---- 第2步：计算左右两个面板的边界框 ----
    # 左侧是态势图绘图区，右侧是信息面板区
    margin = 32
    header_height = 72
    panel_width = 440
    plot_box = (
        margin,
        header_height,
        width - panel_width - margin - 18,
        height - margin,
    )
    panel_box = (
        plot_box[2] + 18,
        header_height,
        width - margin,
        height - margin,
    )
    draw.rounded_rectangle(plot_box, radius=16, fill=PLOT_BACKGROUND, outline="#d9e1ea", width=2)
    draw.rounded_rectangle(panel_box, radius=16, fill=PLOT_BACKGROUND, outline="#d9e1ea", width=2)
    # 顶部标题与右上角时间戳
    _text(draw, (margin, 22), title, title_font)
    _text(
        draw,
        (width - margin, 32),
        f"t = {plan.timestamp:.1f} s  |  {plan.reason}",
        body_font,
        fill=MUTED,
        anchor="ra",
    )

    # ---- 第3步：收集所有实体坐标，计算世界范围 ----
    # 收集保护中心、我方无人机、敌方编队的所有位置，用于确定视口范围
    active_groups = [
        group
        for group in engine.groups.values()
        if group.active and not group.neutralized and not group.controlled
    ]
    all_x = [engine.config.protected_center[0]]
    all_y = [engine.config.protected_center[1]]
    all_x.extend(drone.position[0] for drone in engine.drones.values())
    all_y.extend(drone.position[1] for drone in engine.drones.values())
    all_x.extend(group.position[0] for group in active_groups)
    all_y.extend(group.position[1] for group in active_groups)
    center_x, center_y = engine.config.protected_center
    all_x.extend((center_x - engine.config.warning_radius, center_x + engine.config.warning_radius))
    all_y.extend((center_y - engine.config.warning_radius, center_y + engine.config.warning_radius))

    # ---- 第4步：计算世界坐标到屏幕坐标的变换 ----
    # 保持纵横比等比缩放 (scale)，世界 y 轴朝上 → 屏幕 y 轴朝下时需要翻转
    world_margin = 100.0
    min_x, max_x = min(all_x) - world_margin, max(all_x) + world_margin
    min_y, max_y = min(all_y) - world_margin, max(all_y) + world_margin
    plot_left, plot_top, plot_right, plot_bottom = plot_box
    inner = 42
    usable_width = plot_right - plot_left - 2 * inner
    usable_height = plot_bottom - plot_top - 2 * inner
    scale = min(usable_width / (max_x - min_x), usable_height / (max_y - min_y))
    world_center_x = (min_x + max_x) / 2.0
    world_center_y = (min_y + max_y) / 2.0
    screen_center_x = (plot_left + plot_right) / 2.0
    screen_center_y = (plot_top + plot_bottom) / 2.0

    def to_screen(point):
        """世界坐标 → 屏幕像素坐标变换（y 轴翻转）。"""
        return (
            screen_center_x + (point[0] - world_center_x) * scale,
            screen_center_y - (point[1] - world_center_y) * scale,
        )

    # ---- 第5步：绘制坐标网格和轴线标注 ----
    # 网格线以 250 m 为间距，覆盖整个视口范围
    grid_step = 250
    start_x = int(min_x // grid_step) * grid_step
    start_y = int(min_y // grid_step) * grid_step
    for value in range(start_x, int(max_x) + grid_step, grid_step):
        x, _ = to_screen((value, 0))
        draw.line((x, plot_top + 16, x, plot_bottom - 16), fill=GRID, width=1)
        _text(draw, (x, plot_bottom - 23), str(value), small_font, fill=MUTED, anchor="ms")
    for value in range(start_y, int(max_y) + grid_step, grid_step):
        _, y = to_screen((0, value))
        draw.line((plot_left + 16, y, plot_right - 16, y), fill=GRID, width=1)
        _text(draw, (plot_left + 20, y - 3), str(value), small_font, fill=MUTED)

    # ---- 第6步：绘制保护目标（保护区 + 警戒区双层圆） ----
    protected_center = to_screen(engine.config.protected_center)
    warning_radius = engine.config.warning_radius * scale
    protected_radius = engine.config.protected_radius * scale
    # 警戒圈（外圈，橙色虚线风格）
    draw.ellipse(
        (
            protected_center[0] - warning_radius,
            protected_center[1] - warning_radius,
            protected_center[0] + warning_radius,
            protected_center[1] + warning_radius,
        ),
        outline="#efb366",
        width=3,
    )
    # 保护区（内圈，红色填充）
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
    _text(draw, protected_center, "保护目标", label_font, fill="#a51c30", anchor="mm")
    _text(
        draw,
        (protected_center[0], protected_center[1] - warning_radius - 8),
        f"警戒区 R={engine.config.warning_radius:.0f} m",
        body_font,
        fill="#b36b00",
        anchor="ms",
    )

    task_by_id = engine.tasks
    assignment_by_drone = plan.by_drone()

    # ---- 第7步：绘制分配连线（虚线） ----
    # 先画线再画标记，确保标记不被线条遮盖
    for assignment in plan.assignments:
        task = task_by_id.get(assignment.task_id)
        if task is None or task.group_id not in engine.groups:
            continue
        drone = engine.drones[assignment.drone_id]
        group = engine.groups[task.group_id]
        _dashed_line(
            draw,
            (to_screen(drone.position), to_screen(group.position)),
            fill=MODE_COLORS[task.mode],
            width=3,
        )

    # ---- 第8步：绘制敌方编队 ----
    # 每个编队绘制：成员散布三角标记 + 编队中心圆 + 速度箭头 + 信息标签
    for group in active_groups:
        intent, confidence = group.dominant_intent()
        color = INTENT_COLORS[intent]
        gx, gy = to_screen(group.position)
        # 8a. 绘制编队内各成员（以中心为锚点的散布三角标记）
        for offset_x, offset_y in _member_offsets(group.group_id, group.size):
            mx = gx + offset_x * scale
            my = gy - offset_y * scale   # y 轴翻转
            radius = 7
            draw.polygon(
                ((mx, my - radius), (mx - radius, my + radius), (mx + radius, my + radius)),
                fill=color,
                outline="#7f1d1d",
            )
        # 8b. 编队中心圆（环形标记）
        draw.ellipse((gx - 22, gy - 22, gx + 22, gy + 22), outline=color, width=4)
        # 8c. 速度矢量箭头
        velocity_scale = 3.0
        _arrow(
            draw,
            (gx, gy),
            (
                gx + group.velocity[0] * velocity_scale,
                gy - group.velocity[1] * velocity_scale,
            ),
            fill=color,
            width=4,
        )
        # 8d. 查找该编队对应的当前任务
        task = next(
            (
                item
                for item in engine.tasks.values()
                if item.group_id == group.group_id and item.is_active
            ),
            None,
        )
        mode_text = MODE_LABELS[task.mode] if task else "无任务"
        # 8e. 信息标签：编队ID、意图、置信度、规模、威胁等级、响应模式
        label = (
            f"{group.group_id}  {INTENT_LABELS[intent]} {confidence:.0%}\n"
            f"规模 {group.size}  威胁 {group.threat_level:.0%}  响应 {mode_text}"
        )
        box = draw.multiline_textbbox((0, 0), label, font=body_font, spacing=3)
        label_width = box[2] - box[0] + 16
        label_height = box[3] - box[1] + 12
        label_x = min(gx + 28, plot_right - label_width - 12)
        label_y = max(plot_top + 12, gy - label_height - 20)
        draw.rounded_rectangle(
            (label_x, label_y, label_x + label_width, label_y + label_height),
            radius=7,
            fill="#ffffff",
            outline=color,
            width=2,
        )
        draw.multiline_text(
            (label_x + 8, label_y + 5),
            label,
            font=body_font,
            fill=TEXT,
            spacing=3,
        )

    # ---- 第9步：绘制我方无人机 ----
    # 每个无人机显示为彩色圆点，颜色表示任务模式；中间标注编号
    for drone in engine.drones.values():
        x, y = to_screen(drone.position)
        assignment = assignment_by_drone.get(drone.drone_id)
        if assignment is None:
            color = IDLE
        else:
            task = task_by_id[assignment.task_id]
            color = MODE_COLORS[task.mode]
        # 提取编号（UAV-N 中的 N）
        badge = drone.drone_id.rsplit("-", 1)[-1]
        if badge == drone.drone_id:
            badge = "".join(character for character in drone.drone_id if character.isdigit()) or drone.drone_id
        draw.ellipse((x - 13, y - 13, x + 13, y + 13), fill=color, outline="#ffffff", width=3)
        _text(draw, (x, y - 1), badge, small_font, fill="#ffffff", anchor="mm")

    # ---- 第10步：右侧面板 —— 敌方意图识别 ----
    # 对每个活动编队，显示主意图和所有候选意图的概率棒图
    px1, py1, px2, _ = panel_box
    cursor_y = py1 + 22
    _text(draw, (px1 + 20, cursor_y), "敌方意图识别", heading_font)
    cursor_y += 38
    for group in active_groups:
        intent, confidence = group.dominant_intent()
        color = INTENT_COLORS[intent]
        _text(draw, (px1 + 20, cursor_y), group.group_id, label_font)
        _text(
            draw,
            (px2 - 20, cursor_y + 1),
            f"{INTENT_LABELS[intent]}  {confidence:.0%}",
            body_font,
            fill=color,
            anchor="ra",
        )
        cursor_y += 25
        # 绘制每种意图的概率棒图
        for candidate in Intent:
            probability = float(group.intent_probabilities.get(candidate, 0.0))
            _text(
                draw,
                (px1 + 22, cursor_y),
                INTENT_LABELS[candidate],
                small_font,
                fill=MUTED,
            )
            bar_left, bar_right = px1 + 110, px2 - 46
            # 背景槽
            draw.rounded_rectangle(
                (bar_left, cursor_y + 2, bar_right, cursor_y + 14),
                radius=6,
                fill="#edf1f5",
            )
            # 概率填充条
            draw.rounded_rectangle(
                (
                    bar_left,
                    cursor_y + 2,
                    bar_left + (bar_right - bar_left) * probability,
                    cursor_y + 14,
                ),
                radius=6,
                fill=INTENT_COLORS[candidate],
            )
            _text(
                draw,
                (px2 - 18, cursor_y),
                f"{probability:.0%}",
                small_font,
                fill=TEXT,
                anchor="ra",
            )
            cursor_y += 20
        cursor_y += 12

    # ---- 第11步：右侧面板 —— 我方任务分配 ----
    # 按优先级降序列出所有活跃任务，显示执行状态和分配的无人机
    draw.line((px1 + 20, cursor_y, px2 - 20, cursor_y), fill="#d9e1ea", width=2)
    cursor_y += 18
    _text(draw, (px1 + 20, cursor_y), "我方任务分配", heading_font)
    cursor_y += 36
    for task in sorted(
        (item for item in engine.tasks.values() if item.is_active),
        key=lambda item: (-item.priority, item.task_id),
    ):
        mode_color = MODE_COLORS[task.mode]
        status_label = "执行中" if task.status == TaskStatus.EXECUTING else "等待"
        _text(
            draw,
            (px1 + 20, cursor_y),
            f"{MODE_LABELS[task.mode]} → {task.group_id}",
            label_font,
            fill=mode_color,
        )
        _text(
            draw,
            (px2 - 20, cursor_y + 1),
            f"{status_label}  {task.assigned_count}/{task.requirement.min_agents}",
            body_font,
            fill=TEXT,
            anchor="ra",
        )
        cursor_y += 25
        # 列出该任务分配的无人机及其角色
        assigned = [
            assignment
            for assignment in plan.assignments
            if assignment.task_id == task.task_id
        ]
        if assigned:
            assignment_text = "  ".join(
                f"{item.drone_id}:{item.role}" for item in assigned
            )
        else:
            assignment_text = "尚未分配"
        # 长文本自动换行以适应面板宽度
        assignment_lines = wrap(
            assignment_text,
            width=42,
            break_long_words=False,
            break_on_hyphens=False,
        ) or [assignment_text]
        wrapped_assignment = "\n".join(assignment_lines)
        draw.multiline_text(
            (px1 + 26, cursor_y),
            wrapped_assignment,
            font=small_font,
            fill=MUTED,
            spacing=3,
        )
        cursor_y += 20 * len(assignment_lines) + 10

    # ---- 第12步：图例 ----
    legend_y = min(height - 86, max(cursor_y + 10, py1 + 660))
    _text(draw, (px1 + 20, legend_y), "图例", label_font)
    legend_y += 27
    legend_items = [
        ("我方编号", FRIENDLY),
        ("打击任务", MODE_COLORS[ResponseMode.STRIKE]),
        ("跟踪任务", MODE_COLORS[ResponseMode.TRACK]),
        ("围捕任务", MODE_COLORS[ResponseMode.CAPTURE]),
        ("待命", IDLE),
    ]
    legend_x = px1 + 22
    for label, color in legend_items:
        draw.ellipse((legend_x, legend_y, legend_x + 12, legend_y + 12), fill=color)
        _text(draw, (legend_x + 18, legend_y - 3), label, small_font)
        legend_x += 78
        if legend_x > px2 - 80:
            legend_x = px1 + 22
            legend_y += 22

    # ---- 保存 PNG 文件 ----
    image.save(output, format="PNG")
    return output.resolve()


def main() -> None:
    """命令行入口：构造演示场景并渲染静态态势图。

    用法:
        python -m uav_task_allocation.visualization --allocator greedy
        python -m uav_task_allocation.visualization --allocator pso --output result.png
    """
    from .demo import intent_probabilities, make_demo_engine
    from .models import EnemyGroup

    parser = argparse.ArgumentParser(description="Render the UAV allocation scene")
    parser.add_argument(
        "--allocator",
        choices=("greedy", "exact", "pso"),
        default="greedy",
    )
    parser.add_argument("--output", default="outputs/allocation_scene.png")
    args = parser.parse_args()

    # 使用演示引擎，构造 3 个敌方编队的初始场景
    engine = make_demo_engine(args.allocator)
    groups = [
        EnemyGroup(
            "red-strike",
            (700.0, 0.0),
            (-18.0, 0.0),
            3,
            intent_probabilities(Intent.STRIKE),
            0.95,
        ),
        EnemyGroup(
            "red-recon",
            (500.0, 500.0),
            (-2.0, 1.0),
            2,
            intent_probabilities(Intent.RECONNAISSANCE),
            0.45,
        ),
        EnemyGroup(
            "red-block",
            (450.0, -500.0),
            (-3.0, 2.0),
            3,
            intent_probabilities(Intent.BLOCKING),
            0.65,
        ),
    ]
    plan = engine.update_groups(groups, now=0.0, reason="initial_detection")
    assert plan is not None
    path = render_allocation_scene(engine, plan, args.output)
    print(path)


if __name__ == "__main__":
    main()

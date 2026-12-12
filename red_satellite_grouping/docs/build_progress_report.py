"""生成《年度进展报告》中"红方任务分组分配"负责部分的 Word 文档。

对应模板（附件3）中的蓝字要求：
  1.3  红方行为与轨迹生成（加分组分配，技术路线一页）
  二   取得的主要成果及运用情况（仿真一页）
  3.2  行为生成模块协同（补充说明）
  3.4  超博弈模块协同（补充说明）
  七   后续工作计划与建议（对接接口、可展示的可视化内容）

运行：python red_satellite_grouping/docs/build_progress_report.py
输出：项目根目录下 年度进展报告_红方任务分组分配部分_v3.docx
文中数字来自 outputs_song/grouping_result.json 与 `demo --song` 的实际运行结果
（输入为红方协同行为与轨迹生成模块场景文件中的红蓝初始状态）。
"""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "red_satellite_grouping" / "outputs_song"
OUTPUT = ROOT / "年度进展报告_红方任务分组分配部分_v3.docx"

BODY_FONT = "宋体"
HEAD_FONT = "黑体"


# ----------------------------------------------------------------------
# 基础排版工具
# ----------------------------------------------------------------------
def _set_font(run, name: str, size: float, bold: bool = False) -> None:
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    run.font.size = Pt(size)
    run.bold = bold


def add_rich(par, text: str, size: float = 12, font: str = BODY_FONT, bold: bool = False) -> None:
    """支持 _{下标} 与 ^{上标} 的简易标记，便于在 Word 里写公式符号。"""
    for part in re.split(r"(_\{[^}]*\}|\^\{[^}]*\})", text):
        if not part:
            continue
        run = par.add_run(part[2:-1] if part[:2] in ("_{", "^{") else part)
        _set_font(run, font, size, bold=bold)
        if part.startswith("_{"):
            run.font.subscript = True
        elif part.startswith("^{"):
            run.font.superscript = True


def para(doc, text: str, indent: bool = True, size: float = 12, bold: bool = False,
         align=None, space_after: float = 4):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.line_spacing = 1.3
    pf.space_after = Pt(space_after)
    if indent:
        pf.first_line_indent = Pt(size * 2)
    if align is not None:
        p.alignment = align
    add_rich(p, text, size=size, bold=bold)
    return p


def heading(doc, text: str, size: float, before: float, after: float) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(before)
    p.paragraph_format.space_after = Pt(after)
    add_rich(p, text, size=size, font=HEAD_FONT, bold=True)


def h1(doc, text: str) -> None:
    heading(doc, text, 15, 14, 6)


def h2(doc, text: str) -> None:
    heading(doc, text, 13, 8, 4)


def h3(doc, text: str) -> None:
    heading(doc, text, 12, 4, 2)


def formula(doc, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.2
    add_rich(p, text, size=11.5)


def figure(doc, name: str, width_cm: float, caption: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(str(OUT_DIR / name), width=Cm(width_cm))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(8)
    add_rich(cap, caption, size=10.5)


def table(doc, header: list[str], rows: list[list[str]], widths_cm: list[float], size: float = 10.5) -> None:
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, text in enumerate(header):
        cell = t.rows[0].cells[i]
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_rich(cell.paragraphs[0], text, size=size, font=HEAD_FONT, bold=True)
    for row in rows:
        cells = t.add_row().cells
        for i, text in enumerate(row):
            add_rich(cells[i].paragraphs[0], text, size=size)
    for row in t.rows:
        for i, w in enumerate(widths_cm):
            row.cells[i].width = Cm(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def caption(doc, text: str) -> None:
    para(doc, text, indent=False, size=10.5, align=WD_ALIGN_PARAGRAPH.CENTER)


# ----------------------------------------------------------------------
# 各章节内容
# ----------------------------------------------------------------------
def section_1_3(doc) -> None:
    h2(doc, "1.3 红方协同行为与轨迹生成——红方任务分组分配技术路线")
    para(doc, "【说明】本节为 1.3 中新增的“红方任务分组分配”部分。它位于红方行为生成流程的最前端："
              "先依据 10 颗红星的初始状态确定三个固定编组，再进入各场景内的目标分配、策略组织和行动执行。")

    h3(doc, "（1）问题定位与总体思路")
    para(doc, "10v10 总体任务由三个并行子场景组成：场景 A 对向博弈（H01，燃料最少，对向交会）、场景 B 保持轨道（H02，燃料中等）、"
              "场景 C 同向追逃（H03，燃料最多，主动逃逸）。基线不进行跨场景增援，因此红方 10 颗攻击星必须在任务开始时一次性分成"
              "4/3/3 三个编组，编组规模依据各场景的蓝方防御配置确定（A：3 颗普通防御星，配 4 颗红星；B、C：各 2 颗，配 3 颗），"
              "作为硬约束输入。")
    para(doc, "分组的出发点是：三个场景对红星提出的要求不同。对向博弈要求红星以较高闭合速度逼近；保持轨道要求红星缓慢接近静止目标；"
              "同向追逃要求红星位于目标后方、靠近目标并有足够燃料追赶。而每颗红星的位置、速度和燃料各不相同，能否到达、多快到达、"
              "与哪类场景更匹配，都由初始状态决定。因此“按红方初始状态分组”的含义是：让每颗红星去往动力学上较易到达、运动形态上较为匹配、"
              "并能与同组成员协同的场景。")
    para(doc, "分组结果在整体流程中的位置是：分组确定固定编组及场景码，随后进入该模块已有的流水线——任务层目标分配、"
              "策略组织、行动层输出三维速度增量。分组阶段使用的轨道动力学与任务层一致（CW 相对运动，平均角速度 "
              "n = 0.001108 rad/s，LVLH/RTN 坐标，位置 m、速度 m/s、燃料为累计 Δv 预算 m/s），以保证两层的代价口径可对接。")

    h3(doc, "（2）技术路线")
    para(doc, "技术路线分五步（见图 1），每一步回答分组中的一个具体问题：", indent=False)
    para(doc, "第一步，时间最优代价模型——“能不能到、多快到”。对红星 i 与目标 H_{j} 采用 CW 状态转移矩阵的两脉冲转移，"
              "在转移时间网格上求满足燃料预算 Δv_{i}^{max} 与持续加速度上限 a_{max} 的最短到达时间 T_{ij} 及速度增量 Δv_{ij}：")
    formula(doc, "v_{i}'(t) = Φ_{rv}^{-1}(t)·[ r_{Hj}(t) − Φ_{rr}(t)·r_{i0} ]，Δv_{ij}(t) = ‖v_{i}' − v_{i0}‖")
    formula(doc, "T_{ij} = min{ t : Δv_{ij}(t) ≤ Δv_{i}^{max}，Δv_{ij}(t) ≤ a_{max}·t }，不可达时 T_{ij} = ∞")
    para(doc, "其中 a_{max} 取场景文件中的单步脉冲上限折算值 0.01 m/s²，用来避免预算较大时“最早可行时刻”退化为网格下限。")
    para(doc, "第二步，具有偏好特性的个体特征函数——“适合哪种博弈形态”。提取红星相对目标的距离 ρ、闭合速度 v^{c}、速度航向对齐度 κ、"
              "相对目标的前后位置 s，分别构造三个场景的匹配度 m_{j}(i)∈[0,1]：对向场景偏好 κ→−1 且闭合速度高；保持轨道场景偏好目标近静止、"
              "红方中等闭合速度；同向追逐场景偏好 κ→+1、红方位于目标后方、闭合率较低（目标逃逸较快时为负）。个体效用综合时间、匹配度与燃料：")
    formula(doc, "u_{ij} = w_{1}·exp(−T_{ij}/T_{ref}) + w_{2}·m_{j}(i) − w_{3}·Δv_{ij}/Δv_{i}^{max}")
    para(doc, "第三步，联盟价值——“同组能否协同”。场景 j 的联盟 S 的价值为成员效用之和减去到达时间离散度惩罚，体现同步到达的协同偏好；"
              "整体目标为各联盟价值之和 Φ（均衡性按任务要求暂不纳入）：")
    formula(doc, "V_{j}(S) = Σ_{i∈S} u_{ij} − λ·σ_{T}(S)/T_{ref}，Φ(π) = Σ_{j} V_{j}(S_{j})，s.t. |S_{j}| = c_{j}，c = (4, 3, 3)")
    para(doc, "第四步，一致性拍卖——“如何在星群内部达成一致”。每颗红星以个体效用对场景出价，各星维护本地视图，按通信拓扑与邻居交换声明、"
              "合并视图，被更高出价挤出者释放并重新竞标，直至全体视图一致且全部分配，得到满足容量约束的初始划分。该机制不依赖中心节点，"
              "与该模块任务层已采用的局部消息交互思路一致（当前为同步仿真实现）。")
    para(doc, "第五步，偏好联盟博弈精化——“划分是否稳定”。以拍卖结果为初始划分，允许分属不同联盟的两颗红星互换，仅当 Φ 严格增大才接受。"
              "由于容量固定、划分总数有限（4/3/3 共 4200 种）且每次接受的交换使 Φ 严格上升，该过程在有限步内终止于任何单次交换都无法再改进的稳定划分。"
              "最后以穷举全部 4200 种划分得到的 Φ 最优解作为参照，并与按个体效用排序的贪心分配对比。")
    figure(doc, "fig5_algorithm_flow.png", 7.0, "图 1  红方任务分组分配算法逻辑流程")


def section_2(doc) -> None:
    h1(doc, "二、取得的主要成果及运用情况")
    h2(doc, "2.x 红方任务分组分配仿真结果（补充）")
    para(doc, "【仿真设置】仿真采用 Python 自行实现（numpy 计算、matplotlib 绘图），未使用 STK、GMAT 等仿真平台。输入为红方协同行为与轨迹生成模块三个场景文件中的"
              "红蓝初始状态：10 颗红星（A 场景文件 4 颗、B 3 颗、C 3 颗）及 H01–H03，红星编号按 R01–R10 排列；动力学为 CW 线性相对运动，"
              "平均角速度与任务层一致。需要说明三点：其一，三个场景文件各自使用局部坐标系，分组时将 10 颗红星与 3 个目标的初始状态置于同一任务坐标系下比较，"
              "这是本模块的解释，需与该模块确认；其二，各项权重与匹配度的中心速度是按场景量级设定的（对向约 0.5 m/s、保持约 0.25 m/s、追逐约 −0.3 m/s），"
              "并非实测标定值；其三，此处仿真是分组决策及转移轨迹的解析推演，不是红蓝时间推进的对抗仿真。")
    para(doc, "【分组结果】算法仅依据红星的位置、速度、燃料预算和场景容量，输出 A：R01–R04，B：R05–R07，C：R08–R10，与固定编组一致（表 1）。"
              "表中到达时间为分组阶段的最短转移时间估计（含 0.01 m/s² 加速度上限），不含蓝方防御与末段制动，"
              "与 1.3 节仿真中的捕获时刻（1190–3460 s）属于不同量。")
    table(
        doc,
        ["子场景", "分配红星", "对应目标", "最短到达时间/s", "速度增量/(m/s)", "红星燃料预算/(m/s)"],
        [
            ["A 对向博弈", "R01、R02、R03、R04", "H01", "560 – 580", "5.4 – 5.8", "120"],
            ["B 保持轨道", "R05、R06、R07", "H02", "520 – 540", "5.1 – 5.3", "120"],
            ["C 同向追逃", "R08、R09、R10", "H03", "550 – 570", "5.3 – 5.6", "135"],
        ],
        [2.6, 3.8, 1.8, 2.6, 2.4, 2.6],
        size=10,
    )
    caption(doc, "表 1  分组结果（输入：红方协同行为与轨迹生成模块场景文件中的初始状态）")
    para(doc, "【为什么需要联盟优化而不是各自选择】从个体效用看，R01–R07 七颗红星的最高效用都落在场景 B（保持轨道），"
              "单凭个体偏好会让 B 场景超员而 A 场景缺员。分组必须在容量约束下联合考虑各星的相对优势，这就是引入联盟价值和一致性拍卖的原因。"
              "实际运行中，拍卖 3 轮收敛，得到初始划分 A：R02、R03、R07、R10，B：R01、R04、R06，C：R05、R08、R09（Φ = 21.402）；"
              "联盟博弈随后进行 3 次交换（R10↔R05、R05↔R04、R07↔R01），Φ 依次升至 22.166、22.244、22.303，得到上述固定编组。"
              "穷举 4200 种划分的最优 Φ* = 22.303，与算法结果相同；按个体效用排序的贪心分配停留在 21.402，低 0.901，且编组错误。")
    para(doc, "【区分依据与稳健性】从状态上看，C 组红星距目标更近（到 H02 约 1.9–2.2 km，其余约 2.5–2.9 km）、速度更大、燃料预算更高（135 对 120 m/s），"
              "与同向追逐场景的要求吻合，分离最明显；A 组与 B 组的差别主要体现在闭合速度（对 H01 的闭合速度 A 组 0.61–0.65 m/s，B 组 0.56–0.59 m/s），"
              "区分边界较窄。对此做了检验：（1）打乱红星编号与状态的对应关系，30 次试验分组均保持与原编组等价，说明算法不依赖编号顺序；"
              "（2）对红星初值叠加位置 50 m、速度 0.01 m/s 的噪声（40 组），C 组全部正确，A/B 组约半数（19/40）与原编组一致，其余为 A/B 之间的个别红星互换；"
              "（3）把匹配度与权重参数在 ±10% 内随机扰动（100 组），56 组保持原分组。该结果表明，当前示例数据下分组可以复现，"
              "但 A/B 的区分对初始状态和参数较敏感，需在联调阶段用统一的初始状态校准、并补充更有区分度的特征。")
    figure(doc, "fig1_scenario_grouping.png", 10.0, "图 2  三个子场景中的红方分组结果（蓝方位置取自场景文件）")
    figure(doc, "fig3_convergence.png", 15.5, "图 3  一致性拍卖与联盟博弈的收敛过程（含穷举最优参照）")
    figure(doc, "fig4_trajectories.png", 15.5, "图 4  各红星到所分配目标的 CW 两脉冲转移轨迹（LVLH x-y 平面）")
    para(doc, "【运用情况】目前成果限于项目内部验证：已形成可运行的分组算法代码、读取该模块场景文件的适配层、与其公共帧同形状的分组输出（场景码 "
              "与 10×3 编组矩阵）以及可视化图；尚未接入该模块的运行流程（其固定编组目前在程序中直接设定），也无外部使用记录。")


def section_3_2(doc) -> None:
    h2(doc, "3.2 红方协同行为与轨迹生成模块协同——补充说明")
    para(doc, "红方任务分组分配是行为生成的上游步骤，本阶段与红方协同行为与轨迹生成模块的协同情况如下。", indent=False)
    para(doc, "（1）口径对齐：分组模块已按该模块的公共帧约定读取与输出——对象顺序 R01–R10、H01–H03，场景码 A=1、B=2、C=3，LVLH/RTN 坐标，"
              "位置 m、速度 m/s、燃料为累计 Δv 预算 m/s，动力学平均角速度 0.001108 rad/s，持续加速度上限取场景文件的 0.01 m/s²。", indent=False)
    para(doc, "（2）已完成的交付：能够直接读取其三个场景文件，生成与公共帧同形状的分组输出——长度 10 的场景码（对应 X 的场景列）以及 10×3 的 0/1 编组矩阵"
              "（列对应 H01–H03，每行恰有一个 1，形状与其 A_red 相同，不允许跨场景），以 JSON 形式保存；该输出可作为 A_red 的分组先验，"
              "本模块不替代其任务层生成 A_red。", indent=False)
    para(doc, "（3）一致性核对：在其场景文件的初始状态下，算法得到的分组与其固定编组（R01–R04→H01，R05–R07→H02，R08–R10→H03）一致，已纳入自动测试。", indent=False)
    para(doc, "（4）尚未完成：其程序目前以常量设定固定编组，尚未改为读取分组输出，需经该模块负责人确认后再接入；三个场景文件的局部坐标系在分组时被并置，"
              "该解释待确认；联调时将以统一的初始状态替换并重新校准匹配度参数。上述事项列为后续工作。", indent=False)


def section_3_4(doc) -> None:
    h2(doc, "3.4 超博弈模块协同（温同学）——补充说明")
    para(doc, "按项目说明书，温模块的输入包含红方固定编组（R01–R04→H01，R05–R07→H02，R08–R10→H03），并输出 10×3 的目标分配矩阵 A_red，"
              "每个有效红星每行仅一个 1。分组模块与该接口的关系是：固定编组由分组模块依据红方初始状态给出（场景码与 10×3 编组矩阵），"
              "A_red 中“不允许跨场景分配”的约束即来源于该编组。目前温模块尚未接入，分组输出仅作为其输入样例，"
              "不冒称已完成联调；需要与温同学确认其读取编组的字段与时机。另外，模板标题将该模块写作“蓝方超博弈防御决策”，而说明书与接口文档将其输出写作红方"
              "U_red、A_red，两处表述不一致，本节按接口文档理解，请项目内统一口径。")


def section_7(doc) -> None:
    h1(doc, "七、后续工作计划与建议")
    h2(doc, "7.x 红方任务分组分配：后续需要对接的接口与可展示的可视化内容（补充）")
    h3(doc, "（1）需要对接的接口")
    table(
        doc,
        ["接口", "方向", "内容（与红方协同行为与轨迹生成模块公共帧口径一致）", "对接对象", "待确认事项"],
        [
            ["红方初始状态", "输入",
             "R01–R10 的位置、速度（LVLH/RTN，m、m/s）与累计 Δv 预算 m/s；来自场景文件或公共帧 X 的前 10 行",
             "红方协同行为与轨迹生成模块、刘同学",
             "三个局部坐标系并置为统一任务坐标系的做法；统一初值何时提供"],
            ["高价值目标与场景", "输入",
             "H01–H03 状态及运动类型（对向/保持/逃逸）；场景码 A=1、B=2、C=3；容量 4/3/3",
             "刘同学（统一接口）",
             "容量是否随场景配置变化；目标逃逸机动的给法"],
            ["分组结果", "输出",
             "场景码（长度 10）；10×3 编组矩阵（列对应 H01–H03，每行一个 1）；JSON 文件",
             "红方协同行为与轨迹生成模块（固定编组与 A_red 先验）、温同学（红方固定编组输入）、刘同学（场景划分与日志）",
             "是否由分组输出替代程序内的固定编组常量；是否带 frame_id/版本号；运行中是否允许重新分组（基线不允许）"],
        ],
        [2.2, 1.2, 5.2, 3.6, 4.2],
        size=9.5,
    )
    h3(doc, "（2）后续工作计划")
    para(doc, "①与红方协同行为与轨迹生成模块确认坐标系并置方式、编组输出的接入点，定版接口字段；②使用统一初值替换现有场景文件初始状态，重新标定匹配度参数，"
              "并补充对 A/B 两类场景更有区分度的特征（如红星编队构型、目标威胁关系、燃料裕度），降低对单一闭合速度差的依赖，"
              "同时对参数与初值扰动下的分组稳健性做系统统计；③与任务层的目标转移代价（两脉冲、含终端速度匹配）统一，"
              "并检验 CW 线性模型与两体模型下分组结果的差异；④将编组容量由固定值扩展为上下限区间，研究场景态势变化后的重新分组；"
              "⑤随结题阶段三场景闭环联调，检验分组对后续行为生成与对抗结果的影响。", indent=False)
    h3(doc, "（3）可展示的可视化内容")
    para(doc, "目前已能展示：分组结果总览图（各场景红星、目标、速度矢量）、个体效用热力图、拍卖与联盟博弈收敛曲线、各红星到所分配目标的转移轨迹图以及算法流程图。"
              "联调后可在统一仿真时钟下叠加：以编组着色的红星轨迹、分组结果与各场景事件日志的联合展示，由刘同学的可视化模块承载。", indent=False)


# ----------------------------------------------------------------------
def build() -> Path:
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(2.7)
    sec.top_margin = sec.bottom_margin = Cm(2.5)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_rich(title, "年度进展报告——红方任务分组分配部分", size=18, font=HEAD_FONT, bold=True)
    note = doc.add_paragraph()
    note.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_rich(note, "（对应模板蓝字要求的补充内容，各节编号与模板一致，可直接并入对应位置）", size=10.5)

    section_1_3(doc)
    section_2(doc)
    section_3_2(doc)
    section_3_4(doc)
    section_7(doc)
    doc.save(str(OUTPUT))
    return OUTPUT


if __name__ == "__main__":
    print("已生成：", build())

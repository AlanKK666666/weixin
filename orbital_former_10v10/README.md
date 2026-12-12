# OrbitalFormer-10v10

面向 **10v10 通用航天器集群轨道攻防博弈** 的原创深度学习分组分配算法——**物理偏置联盟 Transformer + 迭代软联盟协同解码 + 群组相对策略优化 (GRPO)**。完全独立于 `AFGNet_DDQN`，不依赖固定 3 场景标签或 `4/3/3` 硬编码容量。

## 核心架构创新

1. **蓝方防御交叉注意力 (`Blue-Defense Cross-Attention`)**：高价值目标（HVT）Token 直接对 3D 蓝方普通防御星状态做距离偏置交叉注意力聚合，端到端感知局部防御压强。
2. **物理偏置双向 Transformer 编码器 (`OrbitalEncoderBlock`)**：将 Hill-CW 三维两脉冲转移物理特征（最短到达时间 $T_{ij}$、燃料占比 $\Delta v_{ij}/\Delta v_i^{\max}$、可达性、闭合速度、航向对齐度）直接作为多头注意力偏置注入红-红自注意力与红-目标交叉注意力中。
3. **非自回归迭代软联盟精化解码器 (`SoftCoalitionRefinementLayer`)**：摒弃序贯 MDP/DDQN 的人为顺序依赖，一次性输出 10 颗红星的联合分配概率矩阵 $P \in \Delta^{10\times M}$，并通过 $R=2$ 轮可微软联盟状态反馈（预期兵力规模、饱和边际收益、预期到达时间离散度）让 10 颗红星并行协同避冲突。
4. **群组相对策略优化 (GRPO) + 测试时并行扩展 (`Best-of-16`)**：单次前向传播并行采样 $G=24$ 组联合分配，用向量化精确势函数计算组内归一化优势直接优化策略，消除 Q-Learning 自举误差；推理期单次前向仅需 ~1–3 ms，支持 `Greedy`、`Best-of-16` 与 `Best-of-16 + Polish` 三档模式。

## 快速运行

```bash
python3 -m orbital_former_10v10.train_and_verify
```

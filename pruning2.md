
## VCP 式剪枝具体怎么实现？

提出的是 **VCP：Multi-view Consistent Pruning，多视角一致的剪枝策略**。
它的目标是：**删除那些对多视角重建质量帮助不大、甚至可能造成冗余的 Gaussian。**

核心思想可以理解为：

```text
不要只看 opacity / scale 来删点，
而是看一个 Gaussian 在多个视角中是否真的有助于重建质量。
```

---

## 1. VCP 和 VCD 共用“多视角高误差区域”思想

VCP 的前半部分和 VCD 很像：

1. 采样 $K$ 个训练视角；
2. 对每个视角渲染图像；
3. 和 GT 图像计算逐像素 $L_1$ 误差；
4. 得到 error map；
5. 归一化；
6. 阈值化得到 high-error mask；
7. 将每个 Gaussian 投影到 2D 图像平面；
8. 统计该 Gaussian 的 2D footprint 内覆盖了多少高误差像素。

也就是说，VCP 仍然关心：

```text
这个 Gaussian 在多个视角中，
是否经常落在重建效果差的区域？
```

论文明确说 VCP 和 VCD 类似，都是根据 Gaussian 对多视角重建质量的影响来打分：

> Similar to VCD, it evaluates the score according to each Gaussian’s impact on multi-view reconstruction quality.
>
> (Ren 等, 2025)

这说明 VCP 不是传统那种只看 Gaussian 自身属性的剪枝，而是把它放到多个视角的重建质量中评估。

---

## 2. 先计算每个视角的整体 photometric loss

和 VCD 不同的是，VCP 还会计算每个视角的整体重建损失：

$$
E^j_{\text{photo}}
=
(1-\lambda)L^j_1
+
\lambda(1-L^j_{\text{SSIM}})

$$

其中：

- $E^j_{\text{photo}}$：第 $j$ 个视角的整体 photometric loss；
- $L^j_1$：该视角的平均 $L_1$ 误差；
- $L^j_{\text{SSIM}}$：该视角的结构相似性；
- $\lambda$：权重，论文实验中设为 $0.2$。

这个损失表示：

```text
当前这个视角整体渲染得好不好？
```

如果某个视角整体 loss 很高，说明这个视角下重建质量差。

---

## 3. 统计 Gaussian footprint 内的高误差像素数

对每个 Gaussian $G_i$，在每个视角 $v_j$ 下，把它投影成 2D footprint：

$$
\Omega_i

$$

然后统计 footprint 里有多少 high-error pixel：

$$
\sum_{p \in \Omega_i}
I(M^j_{\text{mask}}(p)=1)

$$

直观理解：

```text
如果一个 Gaussian 覆盖了很多高误差像素，
说明它所在区域和重建误差有关。
```

但 VCP 不只是看这个数量，还要结合该视角的整体 photometric loss。

---

## 4. 用“高误差像素数 × 视角整体 loss”得到剪枝分数

VCP 的 pruning score 是：

$$
s_p^i
=
N
\left(
\sum_{j=1}^{K}
\left(
\sum_{p \in \Omega_i}
I(M^j_{\text{mask}}(p)=1)
\right)
\cdot
E^j_{\text{photo}}
\right)

$$

其中 $N(\cdot)$ 是归一化操作。

这个公式可以拆成三层理解：

```text
第 1 层：某个 Gaussian 在一个视角中覆盖多少高误差像素
第 2 层：这个视角整体 photometric loss 有多大
第 3 层：对多个视角累加，再归一化
```

所以 VCP 衡量的不是简单的“这个 Gaussian 出现在哪”，而是：

```text
这个 Gaussian 是否反复出现在多视角的高误差区域里，
并且这些视角整体重建质量也不好？
```

论文对这个分数的解释是：

> Here, sip can be interpreted as a quantitative measure of the contribution of the Gaussian primitive Gi to the degradation of the overall rendering quality.
>
> (Ren 等, 2025)

这句话很关键：
VCP 的 $s_p^i$ 更像是在衡量 **这个 Gaussian 和整体渲染质量下降之间的关联程度**。分数越高，越可能说明它是低贡献或冗余 Gaussian。

---

## 5. 分数超过阈值 $\tau_p$ 就剪掉

最后，作者用阈值 $\tau_p$ 判断是否剪枝：

$$
s_p^i > \tau_p

$$

如果满足这个条件，该 Gaussian 会被选中删除。

论文原文说：

> A Gaussian primitive Gi is selected for pruning if its pruning score sip exceeds a predefined threshold τp, indicating that it has relatively low contribution to rendering quality across multiple views.
>
> (Ren 等, 2025)

这句话说明 VCP 的最终决策规则：
**如果一个 Gaussian 的 pruning score 太高，就认为它对多视角渲染质量贡献较低，因此可以剪掉。**

---

## 6. 实际训练中的剪枝频率

论文实验设置中，VCP 的剪枝不是只做一次，而是在训练过程中周期性执行：

- **15K iteration 之前**：每 500 次迭代剪枝一次；
- **15K iteration 之后**：每 3000 次迭代剪枝一次。

此外，补充材料里还提到：

- 15K 之前：沿用 3DGS 的剪枝候选机制，但根据 VCP 分数采样一半候选 Gaussian；
- 15K 之后：删除 opacity 低于 0.1 或 pruning score 超过 0.9 的 Gaussian。

所以 VCP 是嵌入到整个训练过程里的动态剪枝策略。

---

## 关键实现技术点总结


| 技术点                               | 作用                                   |
| -------------------------------------- | ---------------------------------------- |
| **采样多个训练视角 $K$**             | 用多视角信息判断 Gaussian 是否冗余     |
| **计算 per-pixel $L_1$ error map**   | 找出每个视角中重建差的像素             |
| **归一化并阈值化 error map**         | 得到 high-error mask                   |
| **投影 Gaussian 到 2D footprint**    | 判断每个 Gaussian 在图像中影响哪些像素 |
| **统计 footprint 内高误差像素数**    | 衡量 Gaussian 和误差区域的关系         |
| **计算每个视角 photometric loss**    | 衡量该视角整体重建质量                 |
| **高误差像素数 × photometric loss** | 得到更可靠的 pruning score             |
| **跨视角累加并归一化**               | 形成多视角一致的剪枝判断               |
| **超过阈值 $\tau_p$ 删除**           | 剪掉低贡献或冗余 Gaussian              |

---

## 和 VCD 的区别


| 方法    | 目的 | 分数含义                              | 决策           |
| --------- | ------ | --------------------------------------- | ---------------- |
| **VCD** | 增密 | Gaussian 是否持续处在多视角高误差区域 | 分数高 → 增密 |
| **VCP** | 剪枝 | Gaussian 是否与多视角重建质量下降相关 | 分数高 → 剪掉 |

---

## 一句话总结

VCP 的实现可以概括为：

```text
采样多个视角
→ 计算误差图和高误差 mask
→ 看每个 Gaussian 的 footprint 覆盖多少高误差像素
→ 乘上对应视角的整体 photometric loss
→ 多视角累加并归一化
→ 分数高的 Gaussian 被认为低贡献/冗余，执行剪枝
```

它的核心贡献是：
**把剪枝标准从“Gaussian 自身属性”改成“它对多视角重建质量的实际影响”，从而更有针对性地删除冗余 Gaussian。**

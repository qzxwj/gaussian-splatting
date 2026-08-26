
## 剪枝方法实现概览

提出的是 **Reconstruction-aware Pruning Scheduler, RPS**，核心目标是让 3DGS 的剪枝过程不再依赖固定迭代数和固定剪枝比例，而是根据当前模型的**重建质量**动态决定：

1. **什么时候剪枝**；
2. **每次剪多少**；
3. **剪哪些 Gaussian primitives**。

可以概括为：

```text
RPS = 自适应剪枝时机 + 动态剪枝比例 + 时空-频谱重要性评分
```

---

## 1. Refinement Interval Regulation：根据 L1 loss 决定“什么时候剪”

### 核心思想

传统方法通常每隔固定 iteration 剪一次。但作者认为，不同场景的收敛速度不同：简单场景可以更快剪，复杂场景需要更多 refine 时间。因此他们用 **平均 L1 重建损失**作为判断信号。

> After each pruning step, we use the average L1 loss as a criterion to determine whether a further pruning operation should be executed.
>
> (Wang 等, 2026)

这句话说明，RPS 不是按固定时间表剪枝，而是把当前重建质量作为是否继续剪枝的依据。

### 判断条件

设第 $t$ 次剪枝后的平均 L1 loss 为 $L_1^{(t)}$，上一轮记录的 loss 为 $L_1^{(t-1)}$，剪枝触发条件为：

$$
L_1^{(t)} \leq \beta \cdot L_1^{(t-1)}

$$

论文中设置：

$$
\beta = 0.95

$$

也就是说，当前 loss 至少降低到上一阶段的 95% 以下，才认为模型恢复得足够好，可以继续下一次剪枝。

### 实现逻辑

```text
如果当前 L1 loss ≤ 0.95 × 上一轮 L1 loss：
    执行下一轮 prune
否则：
    保持结构不变
    继续 refine 训练
    直到满足 loss 条件，或达到最大 refine 间隔
```

作者还设置了最大 refine 间隔：

$$
Iter_{\max} = 2000

$$

作用是防止模型一直不满足条件，从而导致剪枝流程卡住。

---

## 2. 将 prune-refine 融入训练过程，而不是后处理

这一点很关键。作者不是先训练完完整 3DGS 再单独压缩，而是在训练过程中插入多轮剪枝和恢复。

> To integrate the prune–refine procedure into the training process rather than applying it as a post-processing step [8, 14].
>
> (Wang 等, 2026)

这意味着 RPS 是一种 **training-time compression**，它让模型在被压缩的同时继续适应新的稀疏结构。这样做的好处是：剪枝后模型有机会重新优化剩余 Gaussian 的位置、尺度、颜色和不透明度，而不是被动接受一次性删除带来的质量损失。

---

## 3. Dynamic Pruning Ratio Adjustment：动态决定“每次剪多少”

### 为什么不能固定比例？

作者观察到，训练早期 Gaussian 冗余很多，很多点重叠、贡献小，可以激进剪；但越到后期，剩下的 Gaussian 越重要，如果还按大比例剪，很容易破坏细节。

> Aggressive pruning is allowed in the early stages, and only a relatively few points are removed in the later stages.
>
> (Wang 等, 2026)

这句话直接说明了动态剪枝比例的设计原则：**早期大刀阔斧，后期小心谨慎**。

### 实现公式

作者定义第 $t$ 轮目标保留数量：

$$
N^{(t)} = N_{current} - \frac{N_0 - N_{target}}{2^t}

$$

然后根据当前 primitive 数量 $N_{current}$ 计算当前轮剪枝比例：

$$
R^{(t)} = \frac{N_{current} - N^{(t)}}{N_{current}}

$$

其中：


| 符号          | 含义                                  |
| --------------- | --------------------------------------- |
| $N_0$         | 完成 densification 后的 Gaussian 数量 |
| $N_{target}$  | 预设目标 Gaussian 数量                |
| $N_{current}$ | 当前 Gaussian 数量                    |
| $N^{(t)}$     | 第$t$ 轮希望达到的数量                |
| $R^{(t)}$     | 第$t$ 轮实际剪枝比例                  |

### 技术效果

这个设计让剪枝比例随轮数增加而逐渐减小：

```text
前期：冗余多 → 剪得多
中期：冗余减少 → 剪得适中
后期：剩余点重要 → 剪得少
```

这样可以在保证压缩效率的同时降低过剪风险。

---

## 4. Spatio-spectral Pruning Score：决定“剪哪些 Gaussian”

除了决定什么时候剪、剪多少，RPS 还需要判断每个 Gaussian 的重要性。作者提出 **Spatio-spectral Pruning Score, SPS**，同时考虑空间域和频率域的重要性。

### 4.1 空间域评分

作者借鉴已有方法，用 Gaussian 参数对渲染图像的梯度来衡量重要性：

$$
\tilde{U}_i = (\nabla_{g_i} I_G)^2

$$

其中：


| 符号               | 含义                         |
| -------------------- | ------------------------------ |
| $g_i$              | 第$i$ 个 Gaussian 的参数     |
| $I_G$              | 当前渲染图像                 |
| $\nabla_{g_i} I_G$ | 图像对该 Gaussian 参数的梯度 |

直观理解：如果改变某个 Gaussian 会明显影响渲染图像，那么它的梯度大，说明它重要，不应该被剪。

---

### 4.2 频率域评分

作者认为，仅看空间域会忽略高频细节，比如边缘、纹理、细小结构。因此他们把渲染图像做 FFT，计算频域梯度：

$$
\tilde{U}_i^f =
\sum_{\omega \in \Omega}
w(\omega)
\left|
\nabla_{g_i} \hat{I}_G(\omega)
\right|^2,
\quad
\hat{I}_G = FFT(I_G)

$$

其中 $w(\omega)$ 是频率权重，用来强调有信息量的频带。

权重采用径向形式：

$$
w(\omega) =
\left(
\frac{\|\omega\|}{\omega_{max}}
\right)^{\gamma_f},
\quad
\gamma_f > 0,
\quad
w(0)=0

$$

这意味着高频分量通常会获得更高权重，因此对边缘和纹理有贡献的 Gaussian 更不容易被误删。

---

### 4.3 最终 SPS 评分

最后将空间评分和频域评分归一化后加权融合：

$$
\tilde{U}_i^*
=
\lambda_s
\cdot
\frac{(\nabla_{g_i} I_G)^2}{\|\tilde{U}\|_2}
+
\lambda_f
\cdot
\frac{(\nabla_{g_i} FFT(I_G))^2}{\|\tilde{U}^f\|_2}

$$

其中：


| 参数                                   | 作用                       |
| ---------------------------------------- | ---------------------------- |
| $\lambda_s$                            | 空间域重要性权重           |
| $\lambda_f$                            | 频域重要性权重             |
| $\|\tilde{U}\|_2$、$\|\tilde{U}^f\|_2$ | 归一化项，平衡两个分数尺度 |

最终剪枝时，应该删除 **SPS 分数最低**的 Gaussian primitives，因为它们在空间和频率两个角度都被认为贡献较小。

---

## 5. 整体实现流程

把三个技术点串起来，流程大致如下：

```text
1. 完成原始 3DGS densification，得到初始 Gaussian 数量 N0

2. 设定目标数量 Ntarget，例如保留 10%，即剪掉 90%

3. 每隔一定 iteration 检查一次当前模型：
   - 计算训练集平均 L1 loss
   - 判断是否满足 L1^(t) ≤ β L1^(t-1)

4. 如果满足：
   - 根据动态比例公式计算本轮剪枝比例 R^(t)
   - 对所有 Gaussians 计算 SPS 重要性分数
   - 删除分数最低的一批 Gaussians

5. 如果不满足：
   - 不改变 Gaussian 结构
   - 继续 refine 训练
   - 最多等待 Itermax 次迭代

6. 重复 prune-refine，直到达到目标 Gaussian 数量 Ntarget
```

---

## 关键实现技术点总结


| 技术点                   | 解决的问题                   | 实现方式                                                  |
| -------------------------- | ------------------------------ | ----------------------------------------------------------- |
| **L1 loss 驱动剪枝时机** | 什么时候剪                   | 用$L_1^{(t)} \leq 0.95 L_1^{(t-1)}$ 判断模型是否恢复      |
| **最大 refine 间隔**     | 避免剪枝流程卡住             | 设置$Iter_{\max}=2000$                                    |
| **动态剪枝比例**         | 每轮剪多少                   | 早期剪得多，后期剪得少，比例由$N^{(t)}$ 和 $R^{(t)}$ 计算 |
| **SPS 重要性评分**       | 剪哪些点                     | 融合空间梯度和 FFT 频域梯度                               |
| **训练中渐进剪枝**       | 避免后处理压缩带来的质量损失 | 将 prune-refine 嵌入 3DGS 优化过程                        |
| **目标驱动压缩**         | 控制最终模型大小             | 重复剪枝直到达到$N_{target}$                              |

---

## 一句话概括

该剪枝技术本质上是一个 **“看重建质量再剪枝”的自适应压缩调度器**：用 L1 loss 控制剪枝时机，用动态比例控制剪枝强度，用时空-频谱评分决定删除哪些 Gaussian，从而在高压缩率下尽量保持重建质量。

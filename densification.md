## 增密策略实现概览

**VCD：Multi-view Consistent Densification，多视角一致的增密策略**。
它的核心思想是：

**一个 Gaussian 只有在多个视角中都对应高误差区域，才被认为值得增密。**

---

## 关键实现流程

### 1. 随机采样 K 个训练视角

作者不是每次用所有视角，而是从训练视角中随机采样 K 个视角：

$$
V = \{v_j\}_{j=1}^{K}

$$

对应有：

- ground-truth 图像：$G = \{g_j\}_{j=1}^{K}$
- 当前渲染图像：$R = \{r_j\}_{j=1}^{K}$

论文实验中默认设置：

$$
K = 10

$$

这样做的作用是：**用少量视角近似多视角一致性，避免额外开销太大。**

---

### 2. 对每个视角计算逐像素 $L_1$ 误差

对第 $j$ 个视角的每个像素 $(u,v)$，计算渲染颜色和 GT 颜色之间的误差：

$$
e^j_{u,v}
=
\frac{1}{C'}
\sum_{c'=1}^{C'}
\left|
r^{j,c'}_{u,v}
-
g^{j,c'}_{u,v}
\right|

$$

这里 $C'$ 是颜色通道数，通常是 RGB 三通道。

也就是说，作者先得到一张 **per-pixel error map**，表示当前视角哪里重建得不好。

---

### 3. 对误差图做归一化

作者将逐像素误差归一化，得到 loss map：

$$
M^j = N(\{e^j_{u,v}\})

$$

其中 $N(\cdot)$ 是 min-max normalization。

作用是：
**把不同视角的误差值拉到统一范围，方便用统一阈值判断高误差区域。**

---

### 4. 用阈值 $\tau$ 生成高误差 mask

然后对归一化后的误差图做阈值判断：

$$
M^j_{\text{mask}} = I(M^j > \tau)

$$

如果某个像素满足：

$$
M^j_{\text{mask}}(u,v) = 1

$$

就表示这个像素是 **high-error pixel**，即重建质量较差的区域。

论文中直接说明 VCD 是从 $L_1$ loss map 中找高误差区域：

> it computes the average number of high-error pixels in each Gaussian’s 2D footprint across sampled views, where high-error pixels are identified solely from the per-pixel L1 loss between the ground truth and the rendering.
>
> (Ren 等, 2025)

这句话说明两个关键点：
第一，VCD 看的是 **Gaussian footprint 中的高误差像素数量**；第二，高误差像素来自 **GT 和 rendering 的逐像素 $L_1$ 误差**，而不是 opacity、scale、gradient 这些 Gaussian 自身属性。

---

### 5. 将每个 3D Gaussian 投影到 2D 图像平面

对每个 Gaussian $G_i$，在每个采样视角 $v_j$ 下，将它投影到图像平面，得到它的 2D footprint：

$$
\Omega_i

$$

可以理解为：
这个 Gaussian 在当前视角图像上影响哪些像素。

---

### 6. 统计 footprint 内有多少高误差像素

对于每个 Gaussian，作者统计它的 2D footprint $\Omega_i$ 中有多少像素属于高误差 mask：

$$
\sum_{p \in \Omega_i}
I(M^j_{\text{mask}}(p)=1)

$$

直观理解：

```text
一个 Gaussian 投影覆盖的区域里
如果有很多高误差像素
说明这个 Gaussian 所在区域可能还没重建好
```

---

### 7. 跨 $K$ 个视角取平均，得到 VCD 分数

最终，每个 Gaussian 的 densification importance score 是：

$$
s_d^i
=
\frac{1}{K}
\sum_{j=1}^{K}
\sum_{p \in \Omega_i}
I(M^j_{\text{mask}}(p)=1)

$$

论文对这个分数的解释是：

> where a higher si d indicates that the Gaussian consistently lies in high-error regions across multiple views, thus suggesting it as a candidate for densification.
>
> (Ren 等, 2025)

这句话说明：
$s_d^i$ 越高，代表这个 Gaussian 在多个视角中越稳定地落在高误差区域，因此越可能需要增密。

---

### 8. 只有分数超过阈值 $\tau_d$ 才允许增密

最后，作者用阈值 $\tau_d$ 判断是否增密：

$$
s_d^i > \tau_d

$$

只有满足条件的 Gaussian 才会被选中进行 densification。

论文说：

> A Gaussian primitive Gi is selected for densification only when its importance score si d exceeds a threshold τd, ensuring that new Gaussians focus on under-reconstructed regions across views.
>
> (Ren 等, 2025)

这句话是 VCD 的核心约束：
**不是某个视角误差高就增密，而是该 Gaussian 的多视角重要性分数超过阈值才增密。**

---

## 增密的关键技术点总结


| 技术点                              | 作用                                     |
| ------------------------------------- | ------------------------------------------ |
| **随机采样 $K$ 个视角**             | 用少量视角估计多视角一致性，降低额外开销 |
| **计算 per-pixel $L_1$ loss map**   | 找出当前重建不好的像素区域               |
| **min-max 归一化误差图**            | 让不同视角误差可比较                     |
| **阈值化得到 high-error mask**      | 明确哪些像素属于欠重建区域               |
| **投影 Gaussian 得到 2D footprint** | 判断每个 Gaussian 在图像中影响哪些像素   |
| **统计 footprint 内高误差像素数**   | 衡量该 Gaussian 是否对应欠重建区域       |
| **跨视角取平均得到 $s_d^i$**        | 强制多视角一致，而不是单视角触发         |
| **超过阈值 $\tau_d$ 才增密**        | 严格控制 Gaussian 增长，减少冗余         |

---

## 一句话理解

VCD 的实现可以概括为：

```text
采样多个视角
→ 计算每个视角的误差图
→ 找出高误差像素
→ 看每个 Gaussian 的投影区域覆盖了多少高误差像素
→ 多视角平均
→ 分数高才增密
```

它的本质是：
**把“是否增密”从原来的梯度驱动，改成多视角重建误差驱动，从而只在真正欠重建、且跨视角一致的区域增加 Gaussian。**

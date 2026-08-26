
目标是：把原始 3DGS 里的 Gaussian 分成两类：

```text
SketchGS：结构边界/高频区域，成簇、有规律，适合参数化编码
PatchGS：平滑/低频区域，分散或不适合参数化编码，后续剪枝量化
```

关键实现技术点如下。

---

## 1. 不再依赖 3D 线段，而是直接分析 Gaussian 本身

S&P++ 和之前 Sketch&Patch 的区别是：
以前靠 Line3D++ 提取 3D line segments，再找线附近的 Gaussian；现在直接从 Gaussian 的位置、方向、颜色等属性里找结构簇。

> To overcome these limitations, we introduce a clustering-based partitioning strategy that directly analyzes the Gaussians themselves, discovering structured configurations without relying on external geometric priors.
>
> (Shi 等, 2026)

这说明分组不是基于外部线检测，而是直接在优化后的 3DGS Gaussian 分布上做聚类。

---

## 2. 多准则 DBSCAN 聚类：位置近、方向像、颜色像

作者扩展了 DBSCAN，不只看空间距离，而是同时看三个条件：

### 条件 1：Spatial distance

Gaussian center 在 3D 空间里要足够近：

$$
d_{\text{spatial}}(G_i, G_j) = \|\mu_i - \mu_j\|_2

$$

### 条件 2：Directional distance

Gaussian 的主方向要相似。方向来自 Gaussian covariance 的主方向。

### 条件 3：Color distance

颜色也要相近：

$$
d_{\text{color}}(G_i, G_j) = \|c_i - c_j\|_2

$$

论文中给出的邻居判定条件是：

> We define Gaussian Gj as a neighbor of Gi if and only if all three distance constraints are simultaneously satisfied:
> Gj ∈ N (Gi) ⇔ (dspatial(Gi, Gj ) ≤ εs) ∧ (ddirection(Gi, Gj ) ≤ εd) ∧ (dcolor(Gi, Gj ) ≤ εc)
>
> (Shi 等, 2026)

也就是说，两个 Gaussian 要被认为“属于同一局部结构”，必须同时满足：

```text
空间近 + 方向一致 + 颜色相似
```

这一步的作用是找到具有结构一致性的 Gaussian clusters。

---

## 3. 用 k-d tree 加速邻域搜索

因为一个 3DGS 场景可能有上百万 Gaussian，直接两两比较代价太高。作者先用 **k-d tree** 按空间位置快速找到候选邻居，再检查方向和颜色条件。

简化流程：

```text
所有 Gaussian positions → 建 k-d tree
对每个 Gaussian：
    先找 εs 范围内的空间邻居
    再过滤 direction / color 不满足的
```

这样复杂度从接近 $O(n^2)$ 降到大约：

$$
O(n \log n + nk)

$$

其中 $k$ 是平均空间邻居数。

---

## 4. DBSCAN 形成初始簇：core / border / noise

接着按照 DBSCAN 的逻辑分类：


| 类型         | 含义                                       |
| -------------- | -------------------------------------------- |
| core point   | 满足邻居数量不少于 min samples 的 Gaussian |
| border point | 自己不是 core，但在某个 core 的邻域里      |
| noise point  | 不属于任何簇                               |

然后通过广度优先遍历，把密度连通的 Gaussian 合并成簇。

这一步得到的是**初始候选结构簇**，但还不能全部当成 SketchGS。

---

## 5. 多项式回归评估：这个簇是否适合被参数化表示？

作者认为真正的 SketchGS 不只是“聚在一起”，还应该满足：

> Gaussian 的属性可以由它的位置较好地预测。
>
> Not a source quote

所以对每个簇 $C$，作者用 Gaussian 的 3D position 去拟合四类属性：

- scaling；
- rotation / quaternion；
- opacity；
- color。

使用的是 **Polynomial Regression，多项式回归**。多项式阶数在 $[1, 10]$ 中 grid search。

然后计算预测属性和真实属性之间的 MSE：

$$
\text{MSE}_{\text{combined}}
= \sum_{\text{attr}} w_{\text{attr}} \cdot \text{MSE}_{\text{attr}}

$$

如果误差低，说明这个簇的空间-属性关系很规律，适合压缩成 SketchGS。

如果误差高，说明这个簇虽然被聚出来了，但内部不够规律，不适合直接作为 SketchGS。

---

## 6. 自适应拆分：误差太高的簇继续切小

如果某个 cluster 的 polynomial regression 误差超过阈值 $\tau_{\max}$，作者不会立刻丢掉，而是继续拆分。

拆分依据不是纯空间，而是结合：

```text
位置特征 + 多项式拟合残差特征
```

具体做法：

### Step 1：计算残差

对每个 Gaussian，计算属性预测误差：

```text
residual = |predicted attribute - actual attribute|
```

### Step 2：融合残差和空间位置

构造一个联合特征：

$$
F = [\beta \cdot R \; || \; (1-\beta) \cdot X]

$$

其中：

- $R$ 是残差特征；
- $X$ 是 3D position；
- $\beta$ 控制残差和空间位置的权重。

### Step 3：K-means 子聚类

用 K-means 把这个簇拆成 $k$ 个子簇。

$k$ 会根据误差严重程度动态决定，范围大致是：

$$
k \in [2, \min(4, \lceil \text{MSE}_{\text{combined}} / \tau_{\max} \rceil + 1)]

$$

### Step 4：递归检查

拆完后，每个子簇再重新做多项式回归评估：

```text
误差低 → 接受为 SketchGS candidate
误差高 → 继续拆分
太小 / 超过最大迭代 → 停止
```

---

## 7. IQR 后处理：剔除 scaling 异常的 SketchGS

即使某个簇通过了多项式回归，解码后的 scaling 也可能有异常值，比如生成特别长、特别细、不合理的 Gaussian。

所以作者会：

```text
解码 SketchGS candidate
检查 scaling 分布
用 IQR 找 scaling 离群 Gaussian
把异常 Gaussian 从 SketchGS 移出
```

注意：这些 Gaussian **不是删除**，而是重新归到 PatchGS。

---

## 8. 最终分组规则

最后得到两类：

### SketchGS

满足这些条件的 Gaussian：

```text
被多准则 DBSCAN 聚成簇
+ 多项式回归误差低
+ 簇大小足够
+ IQR 后处理没有被判为 scaling 异常
```

论文总结为：

> SketchGS. Clusters that satisfy multi-criteria DBSCAN coherence, exhibit low polynomial regression error, and meet size constraints.
>
> (Shi 等, 2026)

### PatchGS

剩下的都归为 PatchGS，包括：

```text
没有聚成簇的 Gaussian
聚类后多项式误差一直太高的 Gaussian
簇太小、不值得参数化编码的 Gaussian
IQR 后处理移出的 scaling 异常 Gaussian
```

---

## 一张流程图概括

```text
原始 3DGS Gaussians
        ↓
多准则 DBSCAN 聚类
空间近 + 方向一致 + 颜色相似
        ↓
得到候选 Gaussian clusters
        ↓
对每个 cluster 做多项式回归
用 position 预测 scaling / rotation / opacity / color
        ↓
判断 MSE 是否低于阈值
        ↓
 ┌───────────────┬──────────────────┐
 │ 误差低         │ 误差高             │
 │ 接受为候选     │ 按残差 + 空间特征拆分 │
 └───────────────┴──────────────────┘
        ↓
IQR 检查 scaling 异常值
        ↓
最终 SketchGS
其余全部为 PatchGS
```

---

## 最简总结

这篇文章的分组核心不是简单按位置聚类，而是：

> **先用“空间 + 方向 + 颜色”的多准则 DBSCAN 找相干簇，再用多项式回归误差判断这些簇是否真的有结构规律；能被位置很好预测属性的簇归为 SketchGS，其余归为 PatchGS。**

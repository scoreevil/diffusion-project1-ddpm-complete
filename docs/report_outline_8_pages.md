# 8 页 DDPM 技术报告大纲（含真实图表插入位）

> 建议 A4、正文 10.5–11 pt、单倍行距、页边距 2 cm。每个“第 N 页”后强制分页。
> 本大纲已经链接现有图表和样本网格；写正文时不要把 post-hoc 14.3369 写成正式结果。

## 报告题目

**从零实现 DDPM：噪声调度、EMA、采样器数值稳定性与 CIFAR-10 FID 实验**

核心贡献一句话：从零实现并验证完整 DDPM；在 linear/cosine 三训练种子受控实验中定位
低 SNR 采样数值缺陷，通过统一 `x0` clipping sampler 恢复 cosine 质量，并以预登记
continuation 获得正式 FID-5000 14.8550。

---

## 第 1 页：摘要、研究问题与贡献

### 页面目标

让读者在一页内知道“做了什么、最重要结果是什么、为什么结果可信”。正文约 550–650 字。

### 内容顺序

1. 背景：DDPM 将生成建模转化为多噪声水平的去噪问题。
2. 三个研究问题：
   - 从零实现是否能在 MNIST/CIFAR-10 稳定训练？
   - cosine 是否在相同预算下优于 linear？
   - EMA、sampler 约束和后期训练分别如何影响 FID？
3. 方法概览：T=1000、epsilon prediction、U-Net、EMA、标准 Inception FID。
4. 主要结果：
   - MNIST 50 epoch 可辨认；
   - 200 epoch cosine EMA `15.8441 ± 0.1749`，linear EMA `18.1788 ± 0.1395`；
   - 预登记 epoch 225 continuation 正式 FID `14.8550`；
   - 旧 sampler 导致 cosine EMA `217.4063 ± 89.0184`，修复后恢复。
5. 贡献列表：公式—代码映射、完整实验设施、失败案例的数值诊断、可复现协议。

### 本页结果框

| 数据集/实验 | 最终结果 |
|---|---:|
| MNIST 50 epoch | 可辨认的 64 图网格 |
| CIFAR linear EMA，3 seeds | 18.1788 ± 0.1395 |
| CIFAR cosine EMA，3 seeds | 15.8441 ± 0.1749 |
| continuation 正式结果 | **14.8550** |

---

## 第 2 页：DDPM 数学与代码映射

### 必写公式

前向闭式采样：

$$q(x_t|x_0)=\mathcal N(\sqrt{\bar\alpha_t}x_0,(1-\bar\alpha_t)I)$$

训练目标：

$$L_{simple}=\mathbb E_{t,x_0,\epsilon}\|\epsilon-\epsilon_\theta(x_t,t)\|_2^2$$

反推 `x0` 与 posterior mean：

$$\hat x_0=\frac{x_t-\sqrt{1-\bar\alpha_t}\hat\epsilon}{\sqrt{\bar\alpha_t}},\qquad
\mu_\theta=c_{1,t}\hat x_0+c_{2,t}x_t$$

解释 `extract(...).reshape(B,1,1,1)`、时间嵌入 `(B,C,1,1)` 广播、`t=0` 不加噪声、
schedule 使用 buffer 的原因。

### 图 1：schedule 与 log-SNR

![Figure 1: linear/cosine alpha-bar and log-SNR](figures/schedule_logsnr.png)

**图注要点**：cosine 在大部分时间步保留更多信号，但最后端到达更极端的低 SNR；这既可能
改善训练信号分配，也更容易暴露未约束 `x0_hat` 的数值问题。

### 页末自查回答

用 4–5 句回答：为什么训练预测 epsilon，却仍要逐步采样 `x_{t-1}`？因为闭式公式依赖真实
`x0`/真实噪声，而生成时二者未知；模型给出的近似反向转移需要从先验逐步构造数据分布。

---

## 第 3 页：实现、模型与实验协议

### 模型与训练配置表

| 项目 | MNIST | CIFAR-10 |
|---|---:|---:|
| 图像大小 | 32×32×1 | 32×32×3 |
| base channels | 64 | 128 |
| channel multipliers | [1,2,2] | [1,2,2,2] |
| ResBlocks/stage | 2 | 2 |
| attention | 16×16 | 16×16 |
| batch | 128 | 128 |
| optimizer/lr | AdamW/2e-4 | AdamW/2e-4 |
| T | 1000 | 1000 |
| precision | fp32 | fp16 |

### FID 协议表

| 字段 | 固定值 |
|---|---|
| real/fake | 5000/5000 |
| real split | CIFAR-10 train，关闭 augmentation |
| sample/real seed | 314159 / 271828 |
| feature | Inception 2048-d |
| sampler | `ddpm_clip_x0` |
| 多 seed std | training seed 样本标准差，ddof=1 |

### 可复现设施

说明 checkpoint 保存 model/optimizer/scaler/RNG/config；日志同时输出终端和文件；tmux 支持
断线；JSON 记录真实索引 SHA、包版本、checkpoint 和 sampler；FileZilla 流程使用源码
SHA-256 而不是假设 Git 工作区干净。

### 资源门

RTX 4080 SUPER 上 fp16 batch 128 的 100-step benchmark：无 OOM/NaN/Inf，峰值
6662.9 MiB。强调资源门只决定“能否跑”，不用短跑 loss 推断最终质量。

---

## 第 4 页：MNIST 基础实验与 EMA 反例

### 图 2：训练曲线

![Figure 2: MNIST loss](../runs/mnist_linear_s42/loss_curve.png)

### 图 3：raw/EMA 64 图对比

![Figure 3a: MNIST raw](../runs/mnist_linear_s42/samples_inference_noema/grid.png)

![Figure 3b: MNIST EMA](../runs/mnist_linear_s42/samples_inference_ema/grid.png)

排版建议：两张网格横向各占 48%，训练曲线置于上半页。

### 结果与解释

| 权重 | 平均像素强度 | 前景占比 | 定性观察 |
|---|---:|---:|---|
| raw | 0.1276 | 19.63% | 笔画更粗、数字更多样 |
| EMA 0.9999 | 0.0594 | 11.09% | 笔画更细、偏 1/7 |

结论写成“部分成立”：模型成功，但 EMA 优于 raw 的预期没有在短 MNIST 训练中成立。
解释 EMA 0.9999 的冷启动和有效平均窗口；不把 64 图定性类别覆盖写成严格分布结论。

---

## 第 5 页：CIFAR-10 主实验——schedule 与 EMA

### 图 4：训练 loss

![Figure 4: CIFAR training losses](figures/training_loss_comparison.png)

图注必须提醒：linear/cosine 的 epsilon MSE 受 timestep/SNR 分布影响，数值大小不能跨
schedule 直接解释为生成质量。

### 图 5：三训练种子 FID

![Figure 5: main FID comparison](figures/main_fid_comparison.png)

### 主结果表

| Schedule | raw FID | EMA FID | EMA 改善 |
|---|---:|---:|---:|
| linear | 27.1876 ± 2.2892 | 18.1788 ± 0.1395 | 9.0088 |
| cosine | 29.3622 ± 1.5276 | **15.8441 ± 0.1749** | 13.5181 |

### 本页论点

1. cosine EMA 在相同训练预算下优于 linear EMA 约 2.33 FID。
2. EMA 同时降低平均 FID 和跨 seed 波动，尤其 linear raw→EMA 的稳定性变化明显。
3. 200 epoch 三个 cosine seed 都略高于 15，不能通过挑 seed 声称达标。

---

## 第 6 页：核心失败案例——cosine 纯色块

### 图 6：旧 sampler 的视觉失败

![Figure 6a: linear old-sampler output](../runs/cifar10_linear_s123/samples_final.png)

![Figure 6b: cosine old-sampler failure](../runs/cifar10_cosine_s123/samples_final.png)

### 图 7：修复前后 FID（对数轴）

![Figure 7: sampler correction](figures/sampler_fix_fid.png)

### 必写诊断链

1. 训练 loss 正常 → 排除明显训练崩溃；
2. 三 seed 都失败 → 排除普通随机波动；
3. `t=999` 探针：std 114.63、max 514.70、99.45% 越界；
4. 推导误差放大：
   $$\hat x_0-x_0=-\sqrt{(1-\bar\alpha_t)/\bar\alpha_t}\,\delta$$
5. 单因素修复：clip `x0_hat` 后再算 posterior mean，两个 schedule 同一路径重评；
6. linear 几乎不变、cosine 恢复，形成因果证据。

页末引用：[完整踩坑推导](cosine的纯色问题.md)。

---

## 第 7 页：continuation、多 EMA 与 FID≤15

### 实验设计

- 预先指定 cosine-s123，不选主实验中最低 seed；
- epoch 200→300，LR 5e-5→5e-6 cosine decay；
- 同时维护 EMA 0.999/0.9999；
- 独立 FID-1000 从 8 个候选选择一个；
- 只对所选 epoch 225、EMA 0.9999 做正式 FID-5000。

### 图 8：正式样本网格

![Figure 8: selected CIFAR samples](../runs/cifar10_cosine_s123_continue_e300/samples_formal_selected/grid.png)

### 图 9：checkpoint FID 曲线

![Figure 9: continuation FID](figures/continuation_fid_curve.png)

### 结果表与严谨性说明

| Epoch | FID-5000 | 标签 |
|---:|---:|---|
| 225 | **14.8550** | 预登记正式结果 |
| 250 | 14.3369 | post-hoc |
| 275 | 14.4423 | post-hoc |
| 300 | 14.8098 | post-hoc |

明确写：课程阈值由 14.8550 达成；14.3369 说明后续仍有更优区间，但不能事后替代正式值。
同时指出 continuation 将额外训练与 LR decay 绑定，不能单独归因于其中一个因素。

---

## 第 8 页：结论、局限、可解释性与后续工作

### 结论（四条）

1. 完整 DDPM 代码和设施通过 MNIST/CIFAR-10 验证。
2. cosine 在统一稳定 sampler 下优于 linear；旧 sampler 曾制造完全相反的假结论。
3. EMA 对 CIFAR FID 很重要，但在短 MNIST 上存在冷启动反例。
4. 预登记 continuation 正式 FID 14.8550 达标，post-hoc 曲线提示约 250 epoch 最优。

### 局限

- continuation 只有 seed 123；
- FID 仅 5000 样本，估计噪声高于常见 50k 协议；
- VLB/feature PCA 设施已完成但正式服务器结果待运行；Precision/Recall 和
  timestep-binned error 未完成；
- 未隔离“额外训练”与“LR decay”；
- EMA 0.999 非全程 EMA；
- learned variance、importance-sampled VLB、DDIM 尚未实现。

### 可解释性图表（服务器结果返回后插入；当前不能伪装成已完成结果）

| 计划图 | 回答的问题 | 所需数据 |
|---|---|---|
| VLB bpd violin + 95% CI | 似然上界如何随 checkpoint 变化 | `vlb/vlb_e*.npz` |
| Inception feature PCA density | 真实/生成分布偏移方向 | `features/real_train`、`fake_e*` |
| PCA 按 bpd 改善量着色 | 哪些真实数据区域受益 | `nll_test` features + per-image bpd |
| Precision–Recall | FID 改善来自 fidelity 还是 coverage | 5000 real/fake features |
| timestep-binned MSE vs log-SNR | 哪些噪声区间限制质量 | 验证集逐 t 误差 |
| `x0_hat` 越界率 vs t | clipping 在何处真正生效 | reverse trajectory probes |

### 最后一段

总结最重要学习：实现扩散模型的难点不只在把公式翻译成代码，还在保证训练目标、反向采样、
评测协议和统计选择规则共同正确。最有价值的结果不是最低 FID 本身，而是保留失败、定位
误差放大并用单因素重评建立可信解释。

### 附录引用（不计正文 8 页时可另附）

- [实验时间线](experiment_timeline.md)
- [踩坑记录](pitfall_records.md)
- [服务器复现命令](SERVER_RUNBOOK.md)
- [NLL/PCA 实验协议](nll_pca_experiment.md)
- [各 run 的 experiment_log](../runs/)

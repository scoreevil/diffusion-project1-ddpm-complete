# DDPM 项目实验时间线

> 最后更新：2026-08-11。本文按“发生顺序”记录实现、资源门、正式实验、失败结果、
> 根因定位和后续改进。数值以保存的 JSON/CSV 为准；后见的 post-hoc 最低值不覆盖
> 预登记正式结果。

## 一页总览

| 日期 | 阶段 | 关键问题 | 结果/决定 | 证据 |
|---|---|---|---|---|
| 08-05–08-06 | 从零实现 | schedule、forward/reverse、embedding、U-Net 是否公式一致 | 单元自测和服务器 smoke 全部通过 | `schedule.py`、`diffusion.py`、`model/` |
| 08-06 | MNIST 基础档 | 50 epoch 能否生成可辨认数字 | 成功；raw 笔画更粗，EMA 在短训练中不占优 | `runs/mnist_linear_s42/` |
| 08-06 | CIFAR 资源门 | fp16、batch 128 是否稳定 | 100 steps 通过；峰值 6662.9 MiB | `runs/cifar10_benchmark_fp16_b128/` |
| 08-07–08-08 | 六组主训练 | linear/cosine × 3 seeds | 六组均完成 200 epoch、78000 steps | 六个服务器 run；本地保留 s123 两组 |
| 08-08–08-09 | 首轮 FID | cosine 是否优于 linear | 失败：cosine EMA `217.4063 ± 89.0184`，出现纯色块 | `runs/cifar10_fid_summary/` |
| 08-09 | sampler 根因定位 | 是 schedule、训练还是 reverse sampler？ | `x0_hat` 在最低 SNR 端爆炸；99.45% 像素越界 | [纯色问题详解](cosine的纯色问题.md) |
| 08-09 | 受控修复 | clip x0 后统一重评是否恢复 | cosine EMA 恢复为 `15.8441 ± 0.1749` | `runs/cifar10_fid_summary_ddpm_clip_x0/` |
| 08-10–08-11 | continuation | 更长训练+后期 LR 衰减能否过 15 | epoch 225、EMA 0.9999 正式 FID `14.8550` | `runs/cifar10_cosine_s123_continue_e300/` |
| 08-11 | post-hoc 曲线 | 225 后继续训练如何变化 | 250/275/300 为 14.3369/14.4423/14.8098 | `fid5000_epoch_curve_ema09999/` |

## 1. 实现与测试阶段（08-05–08-06）

实现顺序为 schedule → forward diffusion → reverse sampling → sinusoidal time embedding →
U-Net → 训练/EMA/FID 设施。开发期遇到的典型问题包括：

- 用 `math.cos` 处理 Tensor 导致“only one element tensors”错误，改为 `torch.cos`；
- 将 `.to(torch.tensor)` 误当 dtype 转换，改为显式 `torch.float64`/设备；
- 检查 `roll`、`extract` 和 `(B,C,H,W)` 广播，确保公式系数按 batch timestep 提取；
- 修正 dropout、时间嵌入 `(B,C,1,1)` 广播和显存设备一致性。

服务器环境最终固定为 RTX 4080 SUPER、PyTorch 2.13.0+cu130、CUDA 13.0。smoke
覆盖 checkpoint 保存/恢复、日志模板、采样、mock FID 和真实 FID 小样本链路。

## 2. MNIST 50 epoch（08-06）

配置：linear schedule、T=1000、batch 128、lr 2e-4、EMA 0.9999、fp32、seed 42。
训练 0.739 h，峰值显存 3791.6 MiB，最终 mean MSE 0.014711。

![MNIST training loss](../runs/mnist_linear_s42/loss_curve.png)

| 权重 | 定性结果 | 平均像素强度 | 前景占比（灰度>0.10） |
|---|---|---:|---:|
| raw | 笔画更粗、64 图中数字定性更多样 | 0.1276 | 19.63% |
| EMA 0.9999 | 笔画更细，较集中于 1/7 | 0.0594 | 11.09% |

raw/EMA 网格：

![MNIST raw](../runs/mnist_linear_s42/samples_inference_noema/grid.png)

![MNIST EMA](../runs/mnist_linear_s42/samples_inference_ema/grid.png)

结论：基础档成功，但“EMA 必然优于 raw”的假设不成立。短训练中必须考虑 EMA 冷启动。

## 3. CIFAR-10 资源门与六组训练（08-06–08-08）

100-step benchmark 以 fp16、batch 128 完成，无 OOM/NaN/Inf，峰值 6662.9 MiB，
因此六组正式训练保持相同硬件、batch、模型容量和除 schedule/seed 外的配置。

| Schedule | Seeds | Epochs | Steps/run | 训练时长（s123） | 最终 MSE（s123） |
|---|---|---:|---:|---:|---:|
| linear | 42/123/2026 | 200 | 78000 | 4.232 h | 0.028798 |
| cosine | 42/123/2026 | 200 | 78000 | 4.227 h | 0.053625 |

![Training loss comparison](figures/training_loss_comparison.png)

不同 schedule 的 simplified MSE 标度不可直接当作生成质量排名；正式判断使用固定协议 FID。

## 4. 首轮 FID 失败（08-08–08-09）

评测协议固定 5000 real/5000 fake、sample seed 314159、real seed 271828、同一训练集
子集 SHA-256 和标准 Inception 特征。期间还解决了：

- PyTorch 2.6+ 默认 `weights_only=True` 无法读取含 optimizer/RNG 的可信全状态 checkpoint；
- 首次使用 torch-fidelity 需要下载 Inception 权重，下载慢不等于程序卡死；
- `OMP_NUM_THREADS` 非整数触发 libgomp 警告；
- FID 生成阶段长时间没有新行，但 GPU 100% 利用率说明仍在执行 1000-step 采样。

未裁剪 sampler 的结果：

| Schedule | raw FID | EMA FID |
|---|---:|---:|
| linear | 27.2353 ± 2.2603 | 18.1821 ± 0.1610 |
| cosine | 491.0445 ± 136.9583 | 217.4063 ± 89.0184 |

cosine 的三种子系统性失效，且样本出现黑/白纯色块与彩色噪声。这一结果被保留，未删除。

## 5. sampler 数值诊断与修复（08-09）

在 cosine EMA、`t=999` 探针中：`x0_hat` 标准差 114.63、最大绝对值 514.70，
99.45% 像素越出训练范围。由

$$
\hat x_0-x_0=-\sqrt{\frac{1-\bar\alpha_t}{\bar\alpha_t}}\,\delta
$$

可知低 SNR 会放大噪声预测误差。修复为：预测 epsilon → 反推 `x0_hat` → clip 到
`[-1,1]` → 用 posterior coefficients 计算均值；linear/cosine 统一使用同一个 sampler。

![Sampler fix FID](figures/sampler_fix_fid.png)

修复后结果：

| Schedule | raw FID | EMA FID |
|---|---:|---:|
| linear | 27.1876 ± 2.2892 | 18.1788 ± 0.1395 |
| cosine | 29.3622 ± 1.5276 | **15.8441 ± 0.1749** |

![Main FID comparison](figures/main_fid_comparison.png)

linear 几乎不变、cosine 大幅恢复，支持“sampler 缺陷被 cosine 低 SNR 端放大”的诊断。

## 6. 预登记 continuation 与多 EMA（08-10–08-11）

为避免在六组主结果上反复调参，另建 seed 123 follow-up：从 epoch 200 续训到 300，
LR 由 5e-5 cosine decay 到 5e-6，同时维护 EMA 0.999/0.9999。独立 FID-1000
screening 在 8 个候选中预先选择 epoch 225、EMA 0.9999；随后只运行一次正式 FID-5000。

| 结果 | Epoch | EMA | FID-5000 | 地位 |
|---|---:|---:|---:|---|
| 预登记正式 | 225 | 0.9999 | **14.8550** | 达到课程阈值 |
| post-hoc | 250 | 0.9999 | 14.3369 | 训练动态，不替代正式结果 |
| post-hoc | 275 | 0.9999 | 14.4423 | 训练动态 |
| post-hoc | 300 | 0.9999 | 14.8098 | 训练动态 |

![Continuation FID curve](figures/continuation_fid_curve.png)

![Selected CIFAR samples](../runs/cifar10_cosine_s123_continue_e300/samples_formal_selected/grid.png)

FID-1000 与 FID-5000 的最优 checkpoint 不一致，说明小样本筛查只适合作为预选器。
正式报告必须保留 14.8550；14.3369 只能作为 post-hoc 观察。

## 7. VLB/NLL 与 PCA 可解释性设施（08-11）

为比较 cosine-s123 epoch 50/150/225，新增 `utils/evaluate_vlb.py` 和
`utils/analyze_nll_pca.py`：前者计算 fixed-small variance DDPM 的 variational NLL
upper bound（bits/dim），后者缓存与正式 FID 同源的 Inception-2048 特征，只在固定真实
训练子集上拟合 PCA，再投影真实测试图与三个生成分布。设施支持逐 batch 缓存、断点续跑、
类别 bpd 和 bootstrap 置信区间。

本地 continuation 只有 epoch 300 的 final checkpoint，因此 epoch 225 的正式计算留在
服务器执行。设施完成不等于结果已经产生；运行与解释协议见
[NLL/PCA 实验说明](nll_pca_experiment.md)。

## 8. 当前结论与尚未完成项

已完成：完整 DDPM、MNIST、CIFAR-10 200 epoch、EMA、cosine、三训练种子、标准 FID、
失败案例、continuation/multi-EMA 和阈值结果。

尚未完成或不能过度声称：

- continuation 只跑了 seed 123，不能替代主实验三种子 mean ± std；
- continuation 同时增加训练步数和改变 LR，不能把提升单独归因于 LR decay；
- EMA 0.999 从 epoch 200 raw 初始化，与全程 EMA 0.999 不等价；
- VLB/PCA 设施已完成但正式服务器结果尚未产生；Precision/Recall、timestep-binned
  error、DDIM/少步采样仍属于后续扩展；
- learned variance/VLB importance sampling 尚未实现，且不应被写成当前 FID 改善来源。

对应详细日志：[踩坑汇总](pitfall_records.md)、[实验计划](experiment_plan.md)、
[8 页报告大纲](report_outline_8_pages.md)。

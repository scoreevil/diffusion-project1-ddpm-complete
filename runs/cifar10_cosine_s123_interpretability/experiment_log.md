# Experiment log: cosine-s123 VLB/NLL + shared PCA

## 1. 基本信息

| 字段 | 内容 |
|---|---|
| 实验 ID | `cifar10_cosine_s123_nll_pca_e050_e150_e225` |
| 日期 | 2026-08-12T05:20:12.639178+08:00 |
| 实验者 | 宋其 |
| 目标 | 比较 cosine-s123 epoch 50/150/225 的 VLB/bpd 与生成特征分布演化。 |
| 硬件 | NVIDIA GeForce RTX 4080 SUPER，32760 MiB |
| 平台 | Linux-5.15.0-113-generic-x86_64-with-glibc2.35 |
| 框架 | Python 3.12.3；PyTorch 2.13.0+cu130；CUDA runtime 13.0；cuDNN 92000 |
| 驱动 | NVIDIA 595.71.05（驱动支持 CUDA 13.2） |
| 模型来源 | `cifar10_cosine_s123` 与其 continuation；EMA 0.9999 |
| 源码摘要 | `441bf3e7b9b45d8a22c08336f2a7d416add8504279b4349e1819c15f23bea98b` |

## 2. 假设、预期与不一致解释

- **假设**：后期 checkpoint 的 mean VLB/bpd 降低，生成 Inception 特征分布更接近真实分布。
- **预期**：epoch 225 的 bpd 与真实分布偏移优于 epoch 50；类别改善并非完全均匀。
- **不一致候选原因**：额外训练与 LR decay 混杂；VLB 与 FID 目标不同；二维 PCA 丢失大部分方差。

## 3. 完整协议

```json
{
  "checkpoints": {
    "e050": "runs/cifar10_cosine_s123/ckpt/epoch_050.pt",
    "e150": "runs/cifar10_cosine_s123/ckpt/epoch_150.pt",
    "e225": "runs/cifar10_cosine_s123_continue_e300/ckpt/epoch_225.pt"
  },
  "ema_decay": 0.9999,
  "dataset": "CIFAR-10, 32x32 RGB, normalized to [-1,1]",
  "model": {
    "base_channels": 128,
    "channel_mult": [1, 2, 2, 2],
    "num_res_blocks": 2,
    "attention_resolution": 16,
    "dropout": 0.1
  },
  "diffusion": {"T": 1000, "schedule": "cosine"},
  "nll_metric": "variational NLL upper bound, bits/dim",
  "nll_split": "CIFAR-10 test",
  "nll_num_samples": 5000,
  "nll_batch_size": 64,
  "nll_noise_draws_per_image_timestep": 1,
  "feature_num_samples": 5000,
  "feature_batch_size": 256,
  "feature_space": "Inception-v3 pool3, 2048 dimensions",
  "pca_fit_split": "fixed 5000 CIFAR-10 train images",
  "num_workers": 4,
  "real_seed": 271828,
  "sample_seed": 314159,
  "pca_seed": 123456,
  "sampler": "ddpm_clip_x0"
}
```

## 4. 可复现命令

```bash
NLL_NUM_SAMPLES=5000 FEATURE_NUM_SAMPLES=5000 NLL_BATCH_SIZE=64 FEATURE_BATCH_SIZE=256 NUM_WORKERS=4 bash scripts/run_nll_pca_s123.sh
```

## 5. 数值结果

> 指标是 variational NLL upper bound（bits/dim），不是精确 NLL。

| Tag | Epoch | Mean bpd | Std bpd | 2D PCA centroid distance |
|---|---:|---:|---:|---:|
| e050 | 50 | 4.365369 | 0.589480 | 5.6452 |
| e150 | 150 | 3.648423 | 0.635792 | 1.3755 |
| e225 | 225 | 3.617537 | 0.634960 | 1.1597 |

### 配对改善（正值表示后一个 checkpoint 的 bpd 更低）

| Comparison | Mean improvement | Bootstrap 95% CI | Images improved |
|---|---:|---:|---:|
| e050__to__e150 | 0.716947 | [0.714158, 0.719817] | 100.0% |
| e050__to__e225 | 0.747833 | [0.744882, 0.750761] | 100.0% |
| e150__to__e225 | 0.030886 | [0.030586, 0.031192] | 100.0% |

主要二维 PCA 只解释真实特征方差的 11.47%（PC1 6.56%，PC2 4.91%），因此质心距离仅作为
可视化描述，不替代 2048 维 FID。完整 VLB 分解、类别结果和 bootstrap 统计分别保存在
`vlb/`、`classwise_vlb_bpd.csv` 与 `nll_pca_summary.json`。

### 5.1 可视化结果

- `figures/vlb_bpd_distribution.png`：三个 checkpoint 的逐图 bpd 分布
- `figures/pca_density_comparison.png`：真实/生成共享 PCA 密度
- `figures/pca_nll_improvement.png`：真实 PCA 空间中的逐图 bpd 改善
- `figures/pca_paired_checkpoint_trajectory.png`：checkpoint 配对轨迹
- `figures/classwise_vlb_bpd.png`：类别 VLB 对比
- `features/samples_e050_grid.png`、`samples_e150_grid.png`、`samples_e225_grid.png`：固定 seed 样本网格

### 5.2 与 baseline 对比

| Checkpoint | Mean bpd | 相对 e050 | 2D PCA 质心距离 | 观察 |
|---|---:|---:|---:|---|
| epoch 50 | 4.365369 | baseline | 5.6452 | 纹理和局部色块为主，覆盖不足 |
| epoch 150 | 3.648423 | -0.716947 | 1.3755 | 已形成主要语义与双峰覆盖 |
| epoch 225 | **3.617537** | -0.747833 | **1.1597** | 在 epoch 150 基础上小幅精修 |

## 6. 结论

✅ 假设成立，但解释范围受限。最低 mean VLB/bpd 为 e225；展示的二维 PCA 中，e225 的
生成均值中心也最接近真实中心。图像显示 50→150 是主要语义学习阶段，150→225 主要改善
边缘、颜色和局部细节。二维 PCA 不能替代 2048 维 FID；epoch 150→225 同时包含额外训练
和 continuation LR decay，不能作单因素归因。

## 7. 失败记录与踩坑

- **现象**：CPU smoke 在未启用 AMP 时仍因 float16 autocast 上下文报错。
- **原因**：旧版 PyTorch 会在进入 disabled CPU autocast 前校验不支持的 float16 dtype。
- **修复**：仅 CUDA 且显式 AMP 时创建 autocast，其余路径使用 `nullcontext`。
- **验证**：VLB 分解、缓存、五张图渲染及旧 continuation 测试全部通过。
- **耗时**：未单独计时，不虚构分钟数。
- **教训**：关闭某功能不一定意味着构造其上下文没有副作用，需要覆盖 CPU smoke。

## 8. 下一步

- 已人工阅读五张图并写入实验报告。
- 仅在高维互补证据充分时再做 checkpoint 集成筛查。
- 后续用多个前向噪声 seed 分解 VLB 的图像方差与 Monte Carlo 方差。

## 9. 给未来自己的提醒

VLB 是 NLL 上界，二维 PCA 是描述图；二者都不能替代标准 FID。

## 10. 提交清单（自检）

- [x] 三个 checkpoint、权重类型与源码摘要已记录
- [x] 数据 split、样本数、batch size、随机种子与 sampler 已记录
- [x] 可复制运行命令已保存
- [x] VLB 原始结果、逐时间步分解与配对统计已保存
- [x] 真实/生成特征缓存与五张分析图已保存
- [x] 失败记录、限制与下一步已填写
- [x] `experiment_manifest.csv`、`pip_freeze.txt` 与 GPU 状态快照已保存

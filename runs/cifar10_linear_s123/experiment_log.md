# Experiment Log

> **使用原则**：所有实验（包括失败的）都必须记录。训练自动填写客观字段；
> 假设、失败、现象和结论必须由实验者按真实情况补充。

## Experiment ID

`cifar10_linear_s123`

## 一句话目标

> Linear schedule 的 CIFAR-10 DDPM 在 200 epoch 后，EMA FID-5000 是否达到 15 以下？

---

## 1. 环境信息

| 项目 | 内容 |
|------|------|
| 实验日期 | 2026-08-07T05:29:42.118872+08:00 |
| 实验者 | 宋其                                                         |
| 硬件 | NVIDIA GeForce RTX 4080 SUPER |
| 框架版本 | PyTorch 2.13.0+cu130, CUDA 13.0, cuDNN 92000 |
| 平台 | Linux-5.15.0-113-generic-x86_64-with-glibc2.35 |
| 仓库 | https://github.com/scoreevil/diffusion-project1-ddpm.git |
| Git commit | `2074018be8007ea843130aa4029d9bcbf160478e` |
| Git 分支 | `main` |
| Git tracked worktree | `True`（False 表示干净） |
| 实际源码 SHA-256 | `ecabfcd0d733fd5fccefe0d37a2a25865c2384d8490cccee53d26f741ba639c8`（FileZilla 工作流以此为准） |

---

## 2. 假设与预期

> 必须在查看正式实验结果前确认这些内容。

**假设**：

- 模型能够稳定收敛并生成具有类别多样性的 CIFAR-10 图像
- EMA 权重的 FID 和视觉质量优于 raw 权重

**预期结果**：

- EMA FID-5000 小于或等于 15
- 三个训练 seed 的结果波动可用 mean ± std 描述

**如果与预期不符可能的原因**：

- 模型容量或训练量不足
- 5000 样本 FID 方差较大
- fp16 数值不稳定或 batch size 改变了优化动力学

---

## 3. 配置（完整 hyperparameters）

配置同时保存在 `config.yaml`。

```yaml
output_dir: runs/cifar10_linear_s123
seed: 123
sample_seed: 12345
deterministic: true
experiment:
  experimenter: 宋其
  goal: Linear schedule 的 CIFAR-10 DDPM 在 200 epoch 后，EMA FID-5000 是否达到 15 以下？
  hypothesis:
  - 模型能够稳定收敛并生成具有类别多样性的 CIFAR-10 图像
  - EMA 权重的 FID 和视觉质量优于 raw 权重
  expected_results:
  - EMA FID-5000 小于或等于 15
  - 三个训练 seed 的结果波动可用 mean ± std 描述
  mismatch_reasons:
  - 模型容量或训练量不足
  - 5000 样本 FID 方差较大
  - fp16 数值不稳定或 batch size 改变了优化动力学
  next_steps:
  - 与 cosine schedule 的三种子结果做受控对比
  - 分析误差随 log-SNR 的变化
dataset:
  name: cifar10
  batch_size: 128
  image_size: 32
  num_workers: 4
  root: ./data
model:
  in_channels: 3
  out_channels: 3
  base_channels: 128
  channel_mult:
  - 1
  - 2
  - 2
  - 2
  num_res_blocks: 2
  attn_resolutions:
  - 16
  dropout: 0.1
  image_size: 32
diffusion:
  T: 1000
  beta_schedule: linear
  beta_start: 0.0001
  beta_end: 0.02
optimizer:
  lr: 0.0002
  weight_decay: 0.0
  warmup_steps: 5000
ema_decay: 0.9999
mixed_precision: fp16
training:
  num_epochs: 200
  log_every: 100
  sample_every: 0
  ckpt_every: 0
  epoch_ckpt_every: 50
  grad_clip: 1.0
  final_num_samples: 64
  final_sample_batch_size: 16
wandb:
  enabled: false
  project: ddpm-course
  run_name: cifar10_linear_baseline
```

---

## 4. 运行命令（必须可直接复制粘贴运行）

```bash
/root/autodl-tmp/diffusion-project1-ddpm/.venv/bin/python train.py --config configs/cifar10.yaml --output_dir runs/cifar10_linear_s123 --seed 123 --deterministic
```

恢复来源：`无（从头训练）`

---

## 5. 结果

### 5.1 数值指标

<!-- AUTO_TRAINING_RESULTS_START -->
| 指标 | 数值 | 备注 |
|------|------|------|
| 训练总时长 | 4.232 h | 自动记录 |
| 显存峰值 | 6657.8 MiB | `max_memory_allocated` |
| 最终 epoch mean loss | 0.028798 | 以 `epoch_metrics.csv` 为准 |
| FID | raw 26.3452；EMA 18.3353 | FID-5000，修正后的统一 `ddpm_clip_x0` sampler |
<!-- AUTO_TRAINING_RESULTS_END -->

<!-- AUTO_FID_RESULTS_START -->
- FID-5000 raw，sampler=`ddpm_clip_x0`，sample seed=314159：26.3452
- FID-5000 EMA，sampler=`ddpm_clip_x0`，sample seed=314159：18.3353
- 三训练种子 linear raw：27.1876 ± 2.2892
- 三训练种子 linear EMA：18.1788 ± 0.1395
<!-- AUTO_FID_RESULTS_END -->

### 5.2 可视化结果

- `loss_curve.png`
- `samples_final.png`
- 周期样本位于 `samples/`

### 5.3 与 baseline 对比

| 配置 | FID | 训练时长 | 备注 |
|------|-----|----------|------|
| linear raw，seed 123 | 26.3452 | 同一次训练 | EMA 将 FID 降低 8.0099 |
| linear EMA，seed 123 | 18.3353 | 4.232 h | 未达到 15；与三种子均值 18.1788 接近 |
| cosine EMA，seed 123 | 15.7985 | 4.227 h | 相同训练配置，仅 schedule 不同；明显优于 linear |

---

## 6. 结论

### 6.1 假设是否成立

🟡 部分成立

**简短说明**：训练稳定完成，且 EMA 明显优于 raw，支持前两项假设；但 linear EMA
三种子 `18.1788 ± 0.1395`，稳定地没有达到 FID≤15，因此阈值预期不成立。

### 6.2 现象记录

- raw FID 的跨训练种子波动（std 2.2892）远大于 EMA（std 0.1395），EMA 不仅改善均值，
  也显著降低了训练 seed 敏感性。
- 修正 sampler 前后 linear EMA 几乎不变（18.1821→18.1788），说明 linear 末端的
  `x0_hat` 数值放大较弱，隐藏 sampler 问题主要由 cosine 暴露。

---

## 7. 失败记录与踩坑（强制填写）

> 至少记录一件花费 5 分钟以上定位或解决的问题；禁止虚构。

### 坑 1：训练稳定不等于达到目标 FID

- **现象**：loss 正常下降、样本可辨认、三种子 EMA 结果也非常稳定，但最终均值仍为 18.1788，距离课程阈值 15 较远。
- **猜测原因**：最初需要区分 FID 管线错误、抽样波动与训练配置本身不足。
- **验证过程**：六组评测固定 5000 real/fake、生成 seed、真实子集 seed、Inception 实现和源码指纹；linear EMA 三种子 std 仅 0.1395，排除了偶然 seed 波动作为主要解释。raw/EMA 的大差距又证明 EMA 确实有效。
- **最终方法**：把 linear 保留为受控 baseline，不继续针对它调参；转向表现更好的 cosine，并将后期 LR/训练长度作为独立 follow-up。
- **耗时**：未单独计时；包含 12 项 FID 与汇总核查，超过 5 分钟。
- **教训**：低训练 loss 只能说明噪声预测目标被优化，不能替代分布质量指标；超参结论必须建立在固定评测协议和多训练 seed 上。

---

## 8. 下一步计划

- 已完成与 cosine schedule 的三种子受控对比
- 后续把 cosine continuation 作为独立 follow-up，不覆盖本 200-epoch baseline
- 报告中补充误差随 log-SNR 变化作为解释性分析

---

## 9. 给未来自己的提醒

> EMA 同时改善了 linear 的 FID 均值与跨 seed 稳定性，但优化稳定不代表达到阈值；
> 训练 loss、视觉样本和 FID 必须联合解释。

---

## 10. 提交清单（自检）

- [x] 配置文件已保存到本次 run 的 `config.yaml`
- [x] Git commit hash 已记录
- [x] 训练曲线图已保存（训练结束后自动生成）
- [x] 至少 1 张样本网格图已保存（训练结束后自动生成）
- [x] WandB run 链接已附上（N/A：本实验未启用 WandB）
- [x] 失败记录至少 1 条（人工填写）
- [x] 与 baseline 对比表已填写（人工填写）

<!-- AUTO_FINAL_STATUS_START -->
自动交付物状态：

- [x] `loss_curve.png`
- [x] `samples_final.png`
- [x] `metrics.csv` 与 `epoch_metrics.csv`
- [x] `environment.json` 与 `experiment_manifest.csv`
    <!-- AUTO_FINAL_STATUS_END -->

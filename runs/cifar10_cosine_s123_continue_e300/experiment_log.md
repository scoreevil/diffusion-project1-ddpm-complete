# Experiment Log

> **使用原则**：所有实验（包括失败的）都必须记录。训练自动填写客观字段；
> 假设、失败、现象和结论必须由实验者按真实情况补充。

## Experiment ID

`cifar10_cosine_s123_continue_e300`

## 一句话目标

> 检验后期降低学习率并继续训练，能否使 cosine EMA 的 FID-5000 低于 15。

---

## 1. 环境信息

| 项目 | 内容 |
|------|------|
| 实验日期 | 2026-08-10T23:25:48.845596+08:00 |
| 实验者 | 宋其 |
| 硬件 | NVIDIA GeForce RTX 4080 SUPER |
| 框架版本 | PyTorch 2.13.0+cu130, CUDA 13.0, cuDNN 92000 |
| 平台 | Linux-5.15.0-113-generic-x86_64-with-glibc2.35 |
| 仓库 | https://github.com/scoreevil/diffusion-project1-ddpm.git |
| Git commit | `2074018be8007ea843130aa4029d9bcbf160478e` |
| Git 分支 | `main` |
| Git tracked worktree | `True`（False 表示干净） |
| 实际源码 SHA-256 | `3d4f535e1f22812c142a2eec783f51e4bc351a5cf15ac51f16d513c2a8edafd0`（FileZilla 工作流以此为准） |

---

## 2. 假设与预期

> 必须在查看正式实验结果前确认这些内容。

**假设**：

- 200 epoch 时恒定 2e-4 学习率限制了后期收敛
- epoch 200 到 300 的 cosine LR decay 会改善生成质量
- EMA 0.999 与 0.9999 的最优 checkpoint 可能不同

**预期结果**：

- 独立 FID-1000 screening 选择出的候选优于原 cosine EMA 15.8441
- 选中的唯一候选在正式固定协议 FID-5000 上接近或低于 15

**如果与预期不符可能的原因**：

- FID-1000 的排序噪声可能与 FID-5000 不一致
- 仅降低后期学习率仍不足以弥补模型容量或训练步数差距
- 新增 EMA 0.999 只从 epoch 200 raw 模型初始化，不能代表全程 EMA 0.999

---

## 3. 配置（完整 hyperparameters）

配置同时保存在 `config.yaml`。

```yaml
output_dir: runs/cifar10_cosine_s123_continue_e300
seed: 123
sample_seed: 12345
deterministic: false
experiment:
  id: cifar10_cosine_s123_continue_e300
  experimenter: 宋其
  goal: 检验后期降低学习率并继续训练，能否使 cosine EMA 的 FID-5000 低于 15。
  hypothesis:
  - 200 epoch 时恒定 2e-4 学习率限制了后期收敛
  - epoch 200 到 300 的 cosine LR decay 会改善生成质量
  - EMA 0.999 与 0.9999 的最优 checkpoint 可能不同
  expected_results:
  - 独立 FID-1000 screening 选择出的候选优于原 cosine EMA 15.8441
  - 选中的唯一候选在正式固定协议 FID-5000 上接近或低于 15
  mismatch_reasons:
  - FID-1000 的排序噪声可能与 FID-5000 不一致
  - 仅降低后期学习率仍不足以弥补模型容量或训练步数差距
  - 新增 EMA 0.999 只从 epoch 200 raw 模型初始化，不能代表全程 EMA 0.999
  next_steps:
  - 只用独立 screening seed 比较 epoch 225/250/275/300 与两种 EMA
  - 按最小 FID-1000 的预定规则选择一个候选
  - 只对该候选运行一次原协议 FID-5000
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
  beta_schedule: cosine
optimizer:
  lr: 5.0e-05
  weight_decay: 0.0
  warmup_steps: 0
  continuation_cosine:
    start_epoch: 200
    end_epoch: 300
    start_lr: 5.0e-05
    end_lr: 5.0e-06
ema_decay: 0.9999
ema_decays:
- 0.999
- 0.9999
mixed_precision: fp16
training:
  num_epochs: 300
  log_every: 100
  sample_every: 0
  ckpt_every: 0
  epoch_ckpt_every: 25
  grad_clip: 1.0
  final_num_samples: 64
  final_sample_batch_size: 16
  inherit_elapsed_on_resume: false
wandb:
  enabled: false
  project: ddpm-course
  run_name: cifar10_cosine_s123_continue_e300
```

---

## 4. 运行命令（必须可直接复制粘贴运行）

```bash
/root/autodl-tmp/diffusion-project1-ddpm/.venv/bin/python train.py --config configs/cifar10_cosine_continue_s123.yaml --output_dir runs/cifar10_cosine_s123_continue_e300 --resume runs/cifar10_cosine_s123/ckpt/epoch_200.pt
```

恢复来源：`runs/cifar10_cosine_s123/ckpt/epoch_200.pt`

---

## 5. 结果

### 5.1 数值指标

<!-- AUTO_TRAINING_RESULTS_START -->
| 指标 | 数值 | 备注 |
|------|------|------|
| 训练总时长 | 2.002 h | 自动记录 |
| 显存峰值 | 7142.2 MiB | `max_memory_allocated` |
| 最终 epoch mean loss | 0.053415 | 以 `epoch_metrics.csv` 为准 |
| FID | 14.8550 | epoch 225、EMA 0.9999、预登记唯一正式 FID-5000 |
<!-- AUTO_TRAINING_RESULTS_END -->

<!-- AUTO_FID_RESULTS_START -->
| 阶段 | Epoch | EMA | FID | 协议地位 |
|---|---:|---:|---:|---|
| 独立 screening | 225 | 0.9999 | 50.6707（FID-1000） | 8 候选最小，预先选择 |
| 正式评测 | 225 | 0.9999 | **14.8550**（FID-5000） | 唯一正式结果，达到 ≤15 |
| 训练动态 | 250 | 0.9999 | 14.3369（FID-5000） | post-hoc，不替代正式结果 |
| 训练动态 | 275 | 0.9999 | 14.4423（FID-5000） | post-hoc |
| 训练动态 | 300 | 0.9999 | 14.8098（FID-5000） | post-hoc |

完整 8 候选 screening 排名保存在 `fid_formal_selected/screening_selection.json`；
四 checkpoint 曲线保存在 `fid5000_epoch_curve_ema09999/`。
<!-- AUTO_FID_RESULTS_END -->

### 5.2 可视化结果

- `loss_curve.png`
- `samples_final.png`
- 正式所选模型 64 图：`samples_formal_selected/grid.png`
- FID checkpoint 曲线：`fid5000_epoch_curve_ema09999/fid5000_epoch_curve.md`

### 5.3 与 baseline 对比

| 配置 | FID | 训练时长 | 备注 |
|------|-----|----------|------|
| cosine EMA，200 epoch，三种子均值 | 15.8441 ± 0.1749 | 200 epoch | 主实验 baseline |
| cosine-s123 EMA，200 epoch | 15.7985 | 4.227 h | 同一训练 seed 的直接起点 |
| continuation epoch 225 EMA 0.9999 | **14.8550** | 新增 25 epoch；续训总计 2.002 h 到 epoch 300 | 预登记正式结果，达到阈值 |
| continuation epoch 250 EMA 0.9999 | 14.3369 | post-hoc | 曲线最低，但不能替代正式结果 |

---

## 6. 结论

### 6.1 假设是否成立

🟡 部分成立

**简短说明**：预登记的 epoch 225 EMA 0.9999 正式 FID 为 14.8550，成功达到目标，
并比同 seed 的 200-epoch 结果 15.7985 改善 0.9435。EMA 0.9999 在全部 FID-1000
候选中也优于 EMA 0.999。不过该实验同时增加训练步数并改变后期 LR，不能把改善严格地
单独归因于 LR decay，因此因果假设只判为部分成立。

### 6.2 现象记录

- FID-1000 将 epoch 225 排在第一，但同协议 post-hoc FID-5000 在 epoch 250 最低
  （14.3369）；说明 1000 样本适合低成本筛查，却不足以精确排序相近 checkpoint。
- epoch 250 后 FID 回升到 14.4423/14.8098，而 epsilon MSE 仍近似平台，进一步说明
  训练 loss 与感知质量并非单调对应。
- EMA 0.999 从 epoch 200 raw 初始化，所有 FID-1000 候选均弱于连续继承的 0.9999；
  该比较同时包含 decay 与历史长度差异，不能解释为纯 decay 消融。

---

## 7. 失败记录与踩坑（强制填写）

> 至少记录一件花费 5 分钟以上定位或解决的问题；禁止虚构。

### 坑 1：小样本 screening 与正式 FID 的 checkpoint 排序不一致

- **现象**：独立 FID-1000 选择 epoch 225 EMA 0.9999；补做的 FID-5000 曲线却显示 epoch 250 数值更低（14.3369 vs 14.8550）。
- **猜测原因**：1000 个 real/fake 样本的 FID 估计方差较大，而且 screening 使用与正式评测不同的固定子集/生成 seed。
- **验证过程**：严格保留 epoch 225 为唯一正式结果，再对 250/275/300 使用完全一致的 5000/5000、sample seed 314159、real seed 271828、batch size 128 和相同 Inception 实现；四点真实子集 SHA-256 完全一致。
- **最终方法**：将 250/275/300 明确标为 post-hoc training dynamics，只用于说明最优区间约在 225–275 epoch，不据此回改预登记选择。
- **耗时**：三次额外 FID-5000 采样与聚合，未单独计时，显著超过 5 分钟。
- **教训**：screening 和 formal evaluation 必须使用不同数据预算并提前规定选择规则；看到 post-hoc 更低值也不能 retroactively cherry-pick。

---

## 8. 下一步计划

- 已完成预登记 screening、唯一正式 FID-5000 和 post-hoc checkpoint 曲线
- 若算力允许，对 seed 42/2026 复现同一 continuation recipe，报告 mean ± std
- 补充 feature precision/recall 或 timestep-binned error，解释 fidelity/coverage 与 SNR 区域

---

## 9. 给未来自己的提醒

> 正式结果的可信度来自预先规定协议，而不是从所有已见结果中选择最低数字；
> epoch 250 的 14.3369 是有价值的训练动态证据，但正式阈值结果仍是 epoch 225 的 14.8550。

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

# Experiment Log

> **使用原则**：所有实验（包括失败的）都必须记录。训练自动填写客观字段；
> 假设、失败、现象和结论必须由实验者按真实情况补充。

## Experiment ID

`cifar10_benchmark_fp16_b128`

## 一句话目标

> 在 RTX 4080 SUPER 上验证正式 CIFAR-10 配置能否以 batch size 128、fp16 稳定运行。

---

## 1. 环境信息

| 项目 | 内容 |
|------|------|
| 实验日期 | 2026-08-06T15:43:19.070674+08:00 |
| 实验者 | 宋其                                                     |
| 硬件 | NVIDIA GeForce RTX 4080 SUPER |
| 框架版本 | PyTorch 2.13.0+cu130, CUDA 13.0, cuDNN 92000 |
| 平台 | Linux-5.15.0-113-generic-x86_64-with-glibc2.35 |
| 仓库 | https://github.com/scoreevil/diffusion-project1-ddpm.git |
| Git commit | `2074018be8007ea843130aa4029d9bcbf160478e` |
| Git 分支 | `main` |

---

## 2. 假设与预期

> 必须在查看正式实验结果前确认这些内容。

**假设**：

- 100 个训练 step 内无 OOM、NaN 或 Inf
- 峰值显存低于设备容量，并能记录稳定吞吐量

**预期结果**：

- 完成 100 steps
- 生成 metrics.csv、epoch_metrics.csv、environment.json 和 checkpoint

**如果与预期不符可能的原因**：

- batch size 128 超出显存
- fp16 数值不稳定
- DataLoader 或数据下载成为瓶颈

---

## 3. 配置（完整 hyperparameters）

配置同时保存在 `config.yaml`。

```yaml
output_dir: runs/cifar10_benchmark_fp16_b128
seed: 42
sample_seed: 12345
deterministic: false
experiment:
  experimenter: 宋其
  goal: 在 RTX 4080 SUPER 上验证正式 CIFAR-10 配置能否以 batch size 128、fp16 稳定运行。
  hypothesis:
  - 100 个训练 step 内无 OOM、NaN 或 Inf
  - 峰值显存低于设备容量，并能记录稳定吞吐量
  expected_results:
  - 完成 100 steps
  - 生成 metrics.csv、epoch_metrics.csv、environment.json 和 checkpoint
  mismatch_reasons:
  - batch size 128 超出显存
  - fp16 数值不稳定
  - DataLoader 或数据下载成为瓶颈
  next_steps:
  - 根据显存余量确定 linear/cosine pilot 的统一 batch size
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
  num_epochs: 1
  max_steps: 100
  log_every: 10
  sample_every: 0
  ckpt_every: 0
  epoch_ckpt_every: 0
  grad_clip: 1.0
  final_num_samples: 0
  final_sample_batch_size: 16
wandb:
  enabled: false
  project: ddpm-course
  run_name: cifar10_benchmark_fp16_b128
```

---

## 4. 运行命令（必须可直接复制粘贴运行）

```bash
/root/autodl-tmp/diffusion-project1-ddpm/.venv/bin/python train.py --config configs/cifar10_benchmark.yaml --output_dir runs/cifar10_benchmark_fp16_b128
```

恢复来源：`无（从头训练）`

---

## 5. 结果

### 5.1 数值指标

<!-- AUTO_TRAINING_RESULTS_START -->
| 指标 | 数值 | 备注 |
|------|------|------|
| 训练总时长 | 0.010 h | 自动记录 |
| 显存峰值 | 6662.9 MiB | `max_memory_allocated` |
| 最终 epoch mean loss | 0.890316 | 以 `epoch_metrics.csv` 为准 |
| FID | N/A | 100-step 资源门，不用于质量结论 |
<!-- AUTO_TRAINING_RESULTS_END -->

<!-- AUTO_FID_RESULTS_START -->
本 benchmark 不计算 FID；目标仅为 OOM/NaN/吞吐与显存预检。
<!-- AUTO_FID_RESULTS_END -->

### 5.2 可视化结果

- `loss_curve.png`
- 本资源门设置 `final_num_samples: 0` 且禁用周期采样，因此不产生样本网格；这属于预定协议，不是产物缺失。

### 5.3 与 baseline 对比

| 配置 | FID | 训练时长 | 备注 |
|------|-----|----------|------|
| 目标门槛 | N/A | 100 steps | 无 OOM、NaN、Inf，显存有余量 |
| fp16，batch 128 | N/A | 0.010 h | 峰值 6662.9 MiB，通过资源门 |

---

## 6. 结论

### 6.1 假设是否成立

✅ 假设成立

**简短说明**：100 steps 正常完成，无 OOM、NaN 或 Inf；峰值显存 6662.9 MiB，
因此正式 linear/cosine 训练统一采用 fp16、batch 128。

### 6.2 现象记录

- 本测试禁用了采样，因此 `samples_final.png` 缺失是预期行为，不是交付设施失败。
- 后续 FID 采样中 GPU 显存占用远低于容量但利用率达到 100%，说明显存余量不能直接
  等价为增大 batch 后必然线性加速。

---

## 7. 失败记录与踩坑（强制填写）

> 至少记录一件花费 5 分钟以上定位或解决的问题；禁止虚构。

### 坑 1：用显存占用判断吞吐瓶颈

- **现象**：后续 FID 评测只占用少量显存，却出现 GPU 利用率 100%、功耗约 283 W、风扇 93%；单看“显存没满”容易误以为 batch 可以无限增大并持续提速。
- **猜测原因**：反向扩散的 1000 次串行 U-Net 前向已经使计算单元饱和，瓶颈不再是显存容量。
- **验证过程**：比较不同 FID batch size 的显存占用，并同时观察 GPU utilization、功耗与风扇，而不只看 memory-used。
- **最终方法**：训练 batch 固定为经过资源门验证的 128；FID batch 只在相同协议内逐步增大，并以实际吞吐和 OOM 为准，最终保持正式比较一致。
- **耗时**：未单独计时；包含多档 batch 与 GPU 状态观察，超过 5 分钟。
- **教训**：显存容量、计算利用率和吞吐是三个不同指标；资源 benchmark 必须记录完整状态。

---

## 8. 下一步计划

- 已据此将六组 CIFAR-10 正式训练统一为 fp16、batch 128

---

## 9. 给未来自己的提醒

> 资源门只回答“配置能否稳定运行”，不能用 100-step loss 推断最终 FID；
> 显存有余量也不代表 GPU 尚未计算饱和。

---

## 10. 提交清单（自检）

- [x] 配置文件已保存到本次 run 的 `config.yaml`
- [x] Git commit hash 已记录
- [x] 训练曲线图已保存
- [x] 样本网格不适用（资源门预先禁用采样）
- [x] WandB run 链接已附上（N/A：本实验未启用 WandB）
- [x] 失败记录至少 1 条（人工填写）
- [x] 与 baseline 对比表已填写（人工填写）

<!-- AUTO_FINAL_STATUS_START -->
自动交付物状态：

- [x] `loss_curve.png`
- [x] `samples_final.png` 不适用（`final_num_samples: 0`）
- [x] `metrics.csv` 与 `epoch_metrics.csv`
- [x] `environment.json` 与 `experiment_manifest.csv`
  <!-- AUTO_FINAL_STATUS_END -->

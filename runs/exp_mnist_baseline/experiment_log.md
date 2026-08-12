# Experiment Log

> **使用原则**：所有实验（包括失败的）都必须记录。训练自动填写客观字段；
> 假设、失败、现象和结论必须由实验者按真实情况补充。

## Experiment ID

`exp_mnist_baseline`

## 一句话目标

> MNIST 上训练 50 epoch 后，EMA DDPM 是否能生成视觉可辨认的手写数字？

---

## 1. 环境信息

| 项目 | 内容 |
|------|------|
| 实验日期 | 2026-08-06T13:27:07.389552+08:00 |
| 实验者 | 宋其 |
| 硬件 | NVIDIA GeForce RTX 3060 Laptop GPU |
| 框架版本 | PyTorch 2.5.1, CUDA 12.4, cuDNN 90100 |
| 平台 | Windows-10-10.0.26200-SP0 |
| 仓库 | https://github.com/scoreevil/diffusion-project1-ddpm.git |
| Git commit | `2074018be8007ea843130aa4029d9bcbf160478e` |
| Git 分支 | `main` |

---

## 2. 假设与预期

> 必须在查看正式实验结果前确认这些内容。

**假设**：

- simplified noise-prediction MSE 会稳定下降
- 50 epoch 后固定 seed 样本应出现清晰且具有多样性的数字

**预期结果**：

- 最终 64 图网格中的多数数字可由人眼辨认
- EMA 样本视觉稳定性优于 raw 权重

**如果与预期不符可能的原因**：

- 时间嵌入或采样实现仍有隐藏错误
- 训练长度、模型容量或学习率不合适
- fp32 训练速度不足导致实验中断

---

## 3. 配置（完整 hyperparameters）

配置同时保存在 `config.yaml`。

```yaml
output_dir: runs/exp_mnist_baseline
seed: 42
sample_seed: 12345
deterministic: false
experiment:
  experimenter: 待填写
  goal: MNIST 上训练 50 epoch 后，EMA DDPM 是否能生成视觉可辨认的手写数字？
  hypothesis:
  - simplified noise-prediction MSE 会稳定下降
  - 50 epoch 后固定 seed 样本应出现清晰且具有多样性的数字
  expected_results:
  - 最终 64 图网格中的多数数字可由人眼辨认
  - EMA 样本视觉稳定性优于 raw 权重
  mismatch_reasons:
  - 时间嵌入或采样实现仍有隐藏错误
  - 训练长度、模型容量或学习率不合适
  - fp32 训练速度不足导致实验中断
  next_steps:
  - 完成 raw/EMA 固定 seed 对比
  - 通过后进入 CIFAR-10 linear/cosine pilot
dataset:
  name: mnist
  batch_size: 128
  image_size: 32
  num_workers: 4
  root: ./data
model:
  in_channels: 1
  out_channels: 1
  base_channels: 64
  channel_mult:
  - 1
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
  warmup_steps: 1000
ema_decay: 0.9999
mixed_precision: false
training:
  num_epochs: 50
  log_every: 50
  sample_every: 1000
  ckpt_every: 5000
  epoch_ckpt_every: 10
  grad_clip: 1.0
  final_num_samples: 64
  final_sample_batch_size: 16
wandb:
  enabled: false
  project: ddpm-course
  run_name: mnist_baseline
```

---

## 4. 运行命令（必须可直接复制粘贴运行）

```bash
'C:\Users\win10\anaconda3_new\envs\WAM\python.exe' train.py --config configs/mnist.yaml
```

恢复来源：`无（从头训练）`

---

## 5. 结果

### 5.1 数值指标

<!-- AUTO_TRAINING_RESULTS_START -->
| 指标 | 数值 | 备注 |
|------|------|------|
| 训练状态 | 进行中 | 自动更新 |
| FID | 待评估 | 使用固定评估协议 |
<!-- AUTO_TRAINING_RESULTS_END -->

<!-- AUTO_FID_RESULTS_START -->
FID 结果尚未计算。
<!-- AUTO_FID_RESULTS_END -->

### 5.2 可视化结果

- `loss_curve.png`
- `samples_final.png`
- 周期样本位于 `samples/`

### 5.3 与 baseline 对比

| 配置 | FID | 训练时长 | 备注 |
|------|-----|----------|------|
| baseline | 待填写 | 待填写 | 待填写 |
| 本次实验 | 待填写 | 自动记录 | |

---

## 6. 结论

### 6.1 假设是否成立

待填写：✅ 假设成立 / ❌ 假设不成立 / 🟡 部分成立

**简短说明**：待填写。

### 6.2 现象记录

- 待填写观察到但与预期无关的现象。

---

## 7. 失败记录与踩坑（强制填写）

> 至少记录一件花费 5 分钟以上定位或解决的问题；禁止虚构。

### 坑 1：待填写

- **现象**：待填写
- **猜测原因**：待填写
- **验证过程**：待填写
- **最终方法**：待填写
- **耗时**：待填写
- **教训**：待填写

---

## 8. 下一步计划

- 完成 raw/EMA 固定 seed 对比
- 通过后进入 CIFAR-10 linear/cosine pilot

---

## 9. 给未来自己的提醒

> 待填写本次实验最值得记住的一件事。

---

## 10. 提交清单（自检）

- [x] 配置文件已保存到本次 run 的 `config.yaml`
- [x] Git commit hash 已记录
- [ ] 训练曲线图已保存（训练结束后自动生成）
- [ ] 至少 1 张样本网格图已保存（训练结束后自动生成）
- [ ] WandB run 链接已附上（未启用可注明 N/A）
- [ ] 失败记录至少 1 条（人工填写）
- [ ] 与 baseline 对比表已填写（人工填写）

<!-- AUTO_FINAL_STATUS_START -->
训练尚未结束。
<!-- AUTO_FINAL_STATUS_END -->

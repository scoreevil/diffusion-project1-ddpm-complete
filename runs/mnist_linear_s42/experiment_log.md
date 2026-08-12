# Experiment Log

> **使用原则**：所有实验（包括失败的）都必须记录。训练自动填写客观字段；
> 假设、失败、现象和结论必须由实验者按真实情况补充。

## Experiment ID

`mnist_linear_s42`

## 一句话目标

> MNIST 上训练 50 epoch 后，EMA DDPM 是否能生成视觉可辨认的手写数字？

---

## 1. 环境信息

| 项目 | 内容 |
|------|------|
| 实验日期 | 2026-08-06T13:57:23.349136+08:00 |
| 实验者 | 宋其 |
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
output_dir: runs/mnist_linear_s42
seed: 42
sample_seed: 12345
deterministic: true
experiment:
  experimenter: 宋其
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
/root/autodl-tmp/diffusion-project1-ddpm/.venv/bin/python train.py --config configs/mnist.yaml --output_dir runs/mnist_linear_s42 --seed 42 --deterministic
```

恢复来源：`无（从头训练）`

---

## 5. 结果

### 5.1 数值指标

<!-- AUTO_TRAINING_RESULTS_START -->
| 指标 | 数值 | 备注 |
|------|------|------|
| 训练总时长 | 0.739 h | 自动记录 |
| 显存峰值 | 3791.6 MiB | `max_memory_allocated` |
| 最终 epoch mean loss | 0.014711 | 以 `epoch_metrics.csv` 为准 |
| FID | N/A | 基础档以可辨认样本网格为验收；未用 CIFAR Inception FID 解释 MNIST |
<!-- AUTO_TRAINING_RESULTS_END -->

<!-- AUTO_FID_RESULTS_START -->
本实验未计算 MNIST FID；提交视觉结果使用固定 seed 的 64 图 raw/EMA 网格。
<!-- AUTO_FID_RESULTS_END -->

### 5.2 可视化结果

- `loss_curve.png`
- `samples_final.png`
- 周期样本位于 `samples/`
- EMA 对照：`samples_inference_ema/grid.png`
- raw 对照：`samples_inference_noema/grid.png`

### 5.3 与 baseline 对比

| 配置 | FID | 训练时长 | 备注 |
|------|-----|----------|------|
| raw 权重（baseline） | 未计算 | 同一次训练 | 笔画更粗，64 图网格中数字类型更多样 |
| EMA=0.9999 | 未计算 | 同一次训练 | 笔画更细，较多样本集中于 `1`、`7`；本次视觉结果弱于 raw |

---

## 6. 结论

### 6.1 假设是否成立

🟡 部分成立

**简短说明**：训练 MSE 稳定下降，50 epoch 后 raw 与 EMA 都能生成可辨认数字；
但“EMA 视觉质量优于 raw”的预期未成立。本次相同 seed、相同 batch size 的配对采样中，
raw 笔画更接近 MNIST，并表现出更好的定性类别多样性。

### 6.2 现象记录

- raw 网格平均像素强度为 0.1276，EMA 为 0.0594；以灰度 0.10 为阈值时，
  raw/EMA 前景占比分别为 19.63%/11.09%，支持 raw 笔画更粗的观察。
- EMA 周期样本在约 step 5000–12000 接近全黑，之后逐渐恢复；这与
  `decay=0.9999` 在短训练中的冷启动滞后相符。
- raw 的类别覆盖更好目前只是 64 张样本上的人工观察，尚未经过分类器统计检验，
  因而不能表述为严格的分布结论。

---

## 7. 失败记录与踩坑（强制填写）

> 至少记录一件花费 5 分钟以上定位或解决的问题；禁止虚构。

### 坑 1：EMA 冷启动造成中期样本接近全黑

- **现象**：EMA 周期样本在约 step 5000–12000 变得接近全黑，曾怀疑采样器或训练发生退化；最终 EMA 网格虽可辨认，但笔画比 raw 更细且类别定性上更集中。
- **猜测原因**：首先检查了归一化、采样随机项和训练 loss；随后怀疑 `decay=0.9999` 对本次约 2.3 万 step 的 MNIST 训练来说响应过慢。
- **验证过程**：在相同 seed、相同 batch size 下分别加载 raw/EMA 权重生成 64 图；进一步统计平均像素强度 0.1276/0.0594，以及灰度大于 0.10 的前景占比 19.63%/11.09。训练 loss 始终有限并下降，因此不是 NaN 或模型整体崩溃。
- **最终方法**：保留 EMA 结果，但同时提交 raw/EMA 配对网格并如实报告 EMA 没有在本次短训练上占优；后续短 pilot 不再只依据 EMA 判断训练是否成功。
- **耗时**：未单独计时；包含重新采样、图像对比和像素统计，超过 5 分钟。
- **教训**：EMA 的有效时间窗口必须与总更新步数一起解释，EMA 不是无条件优于 raw 的质量开关。

---

## 8. 下一步计划

- 先运行 CIFAR-10 100-step 资源 benchmark，确定统一 batch size
- 再运行 linear/cosine pilot；短 pilot 必须同时查看 raw，因为 0.9999 EMA 收敛较慢

---

## 9. 给未来自己的提醒

> EMA 并不天然优于 raw；衰减率必须结合总训练步数理解。短 pilot 使用 0.9999 时，
> 应同时检查 raw，不能仅凭尚未成熟的 EMA 样本判断模型是否训练成功。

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

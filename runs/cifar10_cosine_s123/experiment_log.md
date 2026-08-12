# Experiment Log

> **使用原则**：所有实验（包括失败的）都必须记录。训练自动填写客观字段；
> 假设、失败、现象和结论必须由实验者按真实情况补充。

## Experiment ID

`cifar10_cosine_s123`

## 一句话目标

> 在其余配置相同的条件下，cosine schedule 的 CIFAR-10 FID 是否优于 linear schedule？

---

## 1. 环境信息

| 项目 | 内容 |
|------|------|
| 实验日期 | 2026-08-07T01:15:57.609315+08:00 |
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

- cosine 会更均匀地分配不同 SNR 区域的训练难度
- cosine 的 EMA FID-5000 均值低于 linear

**预期结果**：

- 200 epoch 时 cosine 的平均 FID 优于 linear
- timestep-binned error 曲线显示两种 schedule 的优势区域不同

**如果与预期不符可能的原因**：

- 公平对比固定 dropout=0.1，但 cosine 可能需要不同的最优 dropout
- 三个 seed 仍不足以分辨较小差异
- 当前模型容量使 schedule 差异被欠拟合掩盖

---

## 3. 配置（完整 hyperparameters）

配置同时保存在 `config.yaml`。

```yaml
output_dir: runs/cifar10_cosine_s123
seed: 123
sample_seed: 12345
deterministic: true
experiment:
  experimenter: 宋其
  goal: 在其余配置相同的条件下，cosine schedule 的 CIFAR-10 FID 是否优于 linear schedule？
  hypothesis:
  - cosine 会更均匀地分配不同 SNR 区域的训练难度
  - cosine 的 EMA FID-5000 均值低于 linear
  expected_results:
  - 200 epoch 时 cosine 的平均 FID 优于 linear
  - timestep-binned error 曲线显示两种 schedule 的优势区域不同
  mismatch_reasons:
  - 公平对比固定 dropout=0.1，但 cosine 可能需要不同的最优 dropout
  - 三个 seed 仍不足以分辨较小差异
  - 当前模型容量使 schedule 差异被欠拟合掩盖
  next_steps:
  - 计算三训练种子的 mean ± std
  - 进行 SNR 分桶误差和 feature-space 分布分析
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
  run_name: cifar10_cosine_baseline
```

---

## 4. 运行命令（必须可直接复制粘贴运行）

```bash
/root/autodl-tmp/diffusion-project1-ddpm/.venv/bin/python train.py --config configs/cifar10_cosine.yaml --output_dir runs/cifar10_cosine_s123 --seed 123 --deterministic
```

恢复来源：`无（从头训练）`

---

## 5. 结果

### 5.1 数值指标

<!-- AUTO_TRAINING_RESULTS_START -->
| 指标 | 数值 | 备注 |
|------|------|------|
| 训练总时长 | 4.227 h | 自动记录 |
| 显存峰值 | 6657.8 MiB | `max_memory_allocated` |
| 最终 epoch mean loss | 0.053625 | 以 `epoch_metrics.csv` 为准 |
| FID | raw 28.4464；EMA 15.7985 | 修正后的统一 `ddpm_clip_x0` sampler |
<!-- AUTO_TRAINING_RESULTS_END -->

<!-- AUTO_FID_RESULTS_START -->
- 失败基线（未裁剪 sampler）raw/EMA：525.3251 / 159.1435
- 修正后 FID-5000 raw，sampler=`ddpm_clip_x0`：28.4464
- 修正后 FID-5000 EMA，sampler=`ddpm_clip_x0`：15.7985
- 三训练种子 cosine raw：29.3622 ± 1.5276
- 三训练种子 cosine EMA：15.8441 ± 0.1749
<!-- AUTO_FID_RESULTS_END -->

### 5.2 可视化结果

- `loss_curve.png`
- `samples_final.png`（训练结束时由旧 sampler 生成，保留为纯色/噪声失败案例）
- 周期样本位于 `samples/`
- 修复后与 continuation 的可用网格见 `../cifar10_cosine_s123_continue_e300/samples_formal_selected/grid.png`

### 5.3 与 baseline 对比

| 配置 | FID | 训练时长 | 备注 |
|------|-----|----------|------|
| linear EMA，三种子 | 18.1788 ± 0.1395 | 相同 200 epoch 配置 | baseline |
| cosine EMA，三种子 | 15.8441 ± 0.1749 | 相同 200 epoch 配置 | 仅 schedule 不同，降低约 2.33 FID |
| cosine EMA，旧 sampler | 217.4063 ± 89.0184 | 同一 checkpoint | 采样器数值错误导致的失败结果 |

---

## 6. 结论

### 6.1 假设是否成立

✅ 假设成立（以修正后的统一 sampler 为准）

**简短说明**：在相同架构、训练轮数和三训练种子下，cosine EMA 为
`15.8441 ± 0.1749`，优于 linear EMA 的 `18.1788 ± 0.1395`。初次评测的数百 FID
不是 schedule 本身失败，而是低 SNR 端 `x0_hat` 数值爆炸暴露了 sampler 缺陷。

### 6.2 现象记录

- 旧 sampler 下 cosine 网格混有黑/白纯色块和彩色噪声，而训练 loss 有限且稳定；
  这说明问题发生在 reverse sampling，不在训练优化。
- 修复 sampler 后 cosine EMA 从 217.4063 降至 15.8441，linear EMA 基本不变；
  这种差异性响应为根因诊断提供了强证据。
- EMA 相比 raw 的平均改善为 13.5181 FID，说明最终报告必须同时给出 raw/EMA。

---

## 7. 失败记录与踩坑（强制填写）

> 至少记录一件花费 5 分钟以上定位或解决的问题；禁止虚构。

### 坑 1：cosine schedule 生成纯色块、FID 暴涨

- **现象**：三训练种子的 cosine raw/EMA FID 分别高到 `491.0445 ± 136.9583` 和 `217.4063 ± 89.0184`，样本网格出现纯黑、纯白和彩色噪声；linear 同期正常。
- **猜测原因**：先后排查了 schedule 实现、checkpoint、FID 网络和训练稳定性，最终定位到未裁剪的 epsilon-parameterized 反向均值在 cosine 最低 SNR 端放大预测误差。
- **验证过程**：在 `t=999` 探测 EMA checkpoint，得到 `x0_hat` 标准差 114.63、最大绝对值 514.70，99.45% 像素越出 `[-1,1]`；理论上误差被 `sqrt((1-alpha_bar)/alpha_bar)` 放大。训练 loss 有限，排除了训练崩溃。
- **最终方法**：每步先由预测噪声反推 `x0_hat`，裁剪到训练支持 `[-1,1]`，再用 posterior coefficients 计算均值；linear/cosine 全部统一接入该 sampler，并用原 checkpoint 重跑 12 项 FID。
- **耗时**：跨多轮采样、数值探针和 12 项 FID 重评，未单独计时，显著超过 5 分钟。
- **教训**：训练目标正确不保证 sampler 数值稳定；异常只在某个 schedule 出现时，也不能立即把问题归因于 schedule。必须从公式中的误差放大系数和中间张量分布入手。

---

## 8. 下一步计划

- 已完成三训练种子的 mean ± std 与 sampler 受控修复
- 已完成 seed 123 的 epoch 200→300 低 LR continuation，正式 FID 达到 14.8550
- 后续可补 SNR 分桶误差和 feature-space 分布分析

---

## 9. 给未来自己的提醒

> “cosine 失败”最终是 sampler 失败。先保留失败结果，再只修改一个受控因素重评，
> 才能把 schedule 效果与实现错误分离。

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

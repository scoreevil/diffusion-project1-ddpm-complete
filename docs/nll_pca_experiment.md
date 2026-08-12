# Cosine-s123 的 VLB/NLL 与共享 PCA 可解释性实验

## 1. 研究问题

比较 cosine-s123 的 epoch 50、150、225：

1. 数据似然的变分上界是否随训练改善？
2. 生成分布在固定 Inception 特征空间中如何接近真实分布？
3. 改善集中在 CIFAR-10 的哪些类别和哪些真实数据区域？

epoch 225 来自 continuation，因此 150→225 同时改变了训练步数与学习率策略。报告中应称
为“checkpoint trajectory”，不能把差异完全归因于训练 epoch。

## 2. 指标定义

DDPM 不能直接计算精确 NLL。本实验计算负 ELBO：

\[
-\log p_\theta(x_0)
\le L_{\mathrm{VLB}}
=L_0+\sum_{t=2}^{T}
D_{\mathrm{KL}}\left(q(x_{t-1}|x_t,x_0)\Vert
p_\theta(x_{t-1}|x_t)\right)+L_T.
\]

再除以图像维数与 `log(2)`，报告 variational NLL upper bound，单位 bits/dim。`L0`
使用 8-bit discretized Gaussian decoder；反向均值使用与正式采样一致的
`ddpm_clip_x0`；方差使用 fixed-small posterior variance。它不是精确 NLL。
每张图像、每个时间步使用一次 Monte Carlo 前向噪声；三个 checkpoint 采用相同索引、
batch 划分和噪声 seed，因此 checkpoint 差值是配对估计。bootstrap 置信区间反映图像
抽样不确定性，不包含重复扩散噪声带来的额外 Monte Carlo 方差。

PCA 使用标准 FID 同源的 Inception-v3 2048 维特征。PCA 只在固定的 5000 张真实训练图
特征上拟合一次，随后投影三个生成分布和 NLL 测试图像。二维 PCA 只作解释，不替代
2048 维 FID。

## 3. 固定协议

| 项目 | 设置 |
|---|---|
| run | cosine-s123 |
| checkpoint | epoch 50 / 150 / 225 |
| weights | EMA 0.9999 |
| sampler | `ddpm_clip_x0`, T=1000 |
| VLB data | CIFAR-10 test，无增强，固定 5000 张 |
| VLB data/noise seed | 20260811 / 424242 |
| PCA real data | CIFAR-10 train，无增强，固定 5000 张 |
| generated features | 每个 checkpoint 5000 张 |
| PCA real/sample seed | 271828 / 314159 |
| PCA fit | 只在 real-train Inception-2048 特征上拟合 |

VLB 与生成特征均按 batch 独立设置可复现 seed，并逐 batch 缓存。中断后重新运行同一命令
会验证设置并跳过合法缓存；更改样本数、batch size 或 seed 时应使用新的 `OUTPUT_DIR`。

## 4. 服务器所需 checkpoint

```text
runs/cifar10_cosine_s123/ckpt/epoch_050.pt
runs/cifar10_cosine_s123/ckpt/epoch_150.pt
runs/cifar10_cosine_s123_continue_e300/ckpt/epoch_225.pt
```

本地 continuation 目录只有 `final.pt`，因此完整实验应在仍保存 `epoch_225.pt` 的服务器
执行。脚本会验证三个 checkpoint 的 epoch、训练 seed、cosine schedule 和 EMA 0.9999。

## 5. 同步与安装

将以下内容保持相对路径同步到服务器：

```text
train.py
evaluate.py
sample.py
requirements-experiment.txt
utils/
scripts/
docs/
README.md
```

`dataset.py`、`diffusion.py`、`schedule.py`、`model/` 没有因本实验改动，但服务器必须已有
与当前项目相同的版本。服务器原根目录中的以下旧实验工具已迁入 `utils/`，确认新文件
上传成功后可通过 FileZilla 删除旧副本：

```text
aggregate_fid.py
checkpoint_io.py
experiment_logging.py
sample_checkpoints.py
select_fid_checkpoint.py
test_continuation_facilities.py
test.py
```

安装或补齐依赖：

```bash
cd /root/autodl-tmp/diffusion-project1-ddpm
source .venv/bin/activate
python -m pip install -r requirements-experiment.txt
```

如果服务器已经缓存标准 FID Inception 权重，不会重新下载。也可以把
`weights-inception-2015-12-05-6726825d.pth` 上传到项目根目录，驱动脚本会自动使用它；
或者设置 `INCEPTION_WEIGHTS=/absolute/path/to/weights.pth`。

## 6. 同步后 preflight

```bash
cd /root/autodl-tmp/diffusion-project1-ddpm
source .venv/bin/activate
sed -i 's/\r$//' scripts/*.sh
bash -n scripts/*.sh
python -m py_compile train.py evaluate.py sample.py utils/*.py
python -m unittest -v \
  utils.test_continuation_facilities \
  utils.test_interpretability_facilities
```

## 7. 小样本 smoke

smoke 使用独立目录，不会污染正式结果：

```bash
OUTPUT_DIR=runs/cifar10_cosine_s123_interpretability_smoke \
NLL_NUM_SAMPLES=8 \
FEATURE_NUM_SAMPLES=64 \
NLL_BATCH_SIZE=4 \
FEATURE_BATCH_SIZE=32 \
NUM_WORKERS=2 \
bash scripts/run_nll_pca_s123.sh
```

通过标准：三个 VLB JSON 均为有限值；五张 PNG、`analysis.md`、summary CSV/JSON 均生成；
无 OOM、NaN、缓存设置冲突。

## 8. 正式运行命令

正式 VLB 使用固定 5000 张 test 图像；如果时间受限，可将其改为 1000，但必须在报告中
写明是固定 1000-image subset，不能简称“CIFAR-10 test NLL”。

```bash
tmux new-session -d -s ddpm_nll_pca
tmux send-keys -t ddpm_nll_pca \
  "cd /root/autodl-tmp/diffusion-project1-ddpm && source .venv/bin/activate && export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 && NLL_NUM_SAMPLES=5000 FEATURE_NUM_SAMPLES=5000 NLL_BATCH_SIZE=64 FEATURE_BATCH_SIZE=256 NUM_WORKERS=4 bash scripts/run_nll_pca_s123.sh" C-m
tmux attach-session -t ddpm_nll_pca
```

断线后重新查看：

```bash
tmux attach-session -t ddpm_nll_pca
```

若 session 已结束：

```bash
tail -n 100 runs/cifar10_cosine_s123_interpretability/logs/run_nll_pca.log
```

## 9. 主要产出

```text
runs/cifar10_cosine_s123_interpretability/
├── analysis.md
├── nll_pca_summary.csv
├── nll_pca_summary.json
├── classwise_vlb_bpd.csv
├── experiment_log.md
├── experiment_manifest.csv          # 完整 36 字段
├── vlb/
│   ├── vlb_e050.npz / vlb_e150.npz / vlb_e225.npz
│   ├── vlb_e050.json / vlb_e150.json / vlb_e225.json
│   └── *_timesteps.csv
├── features/
│   ├── real_train/
│   ├── nll_test/
│   ├── fake_e050/e150/e225/
│   └── samples_e050/e150/e225_grid.png
└── figures/
    ├── vlb_bpd_distribution.png
    ├── pca_density_comparison.png
    ├── pca_nll_improvement.png
    ├── classwise_vlb_bpd.png
    └── pca_paired_checkpoint_trajectory.png
```

## 10. 分析边界

- bpd 越低表示变分似然上界更好，但不保证 FID 更低。
- PCA 图必须报告 PC1/PC2 解释方差；二维重合不能证明 2048 维分布一致。
- `pca_nll_improvement.png` 的正值表示后期 checkpoint 对该真实图像的 VLB 更低。
- 三个模型使用相同 batch RNG seed，允许观察相同随机路径下的 checkpoint 变化；它不等于
  确定性逐样本语义对应。
- 自动输出的 feature-mean residual cosine 只能用于提出集成假设，不能单独证明分布互补。

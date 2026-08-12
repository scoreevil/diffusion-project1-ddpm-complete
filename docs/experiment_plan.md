# DDPM 实验执行计划与进度

> 本文件是实验的唯一进度来源。每完成一步，都在这里勾选、记录命令、结果、
> 异常和下一步。完整服务器命令见 `SERVER_RUNBOOK.md`。

> 2026-08-11 整理：全部 Bash 驱动迁入 `scripts/`；项目文档统一迁入 `docs/`；
> 完整实验顺序见 `experiment_timeline.md`，报告写作见 `report_outline_8_pages.md`。

## 0. 总体研究问题

主线：**noise schedule 如何重新分配不同 SNR 区域的去噪难度，并进一步影响
生成质量、分布覆盖、EMA 效果与采样效率？**

执行顺序：

```text
实验设施修复
→ MNIST 50 epoch
→ CIFAR linear/cosine 小跑
→ 2 schedules × 3 seeds × 200 epoch
→ 固定协议 FID 与 EMA 对比
→ SNR/分布可解释性分析
→ DDIM/混合精度扩展
→ 8 页报告
```

## 1. 已完成：核心代码

- [x] linear beta schedule
- [x] cosine beta schedule
- [x] `q_sample`
- [x] simplified noise-prediction loss
- [x] 单步 DDPM reverse sampling
- [x] 完整 DDPM sampling loop
- [x] sinusoidal timestep embedding
- [x] 带 timestep 注入的 ResBlock
- [x] schedule、diffusion、embedding、U-Net 自测全部通过

## 2. 已完成：实验设施修复（2026-08-06）

### 2.1 训练记录与交付物

- [x] `metrics.csv`：step、loss、lr、grad norm、速度、累计时间、峰值显存
- [x] `epoch_metrics.csv`：epoch mean loss、epoch 耗时等
- [x] `experiment_manifest.csv`：覆盖日志模板全部字段的机器可读记录
- [x] `experiment_log.md`：模板 1–10 全部章节，自动填环境/配置/命令/结果
- [x] 修复训练结束后第 10 节曲线/样本网格勾选状态未同步的问题；本次 MNIST 日志已同步
- [x] FID 评估完成后自动回填 Markdown 与 CSV manifest
- [x] 自动生成并可从 CSV 重建 `loss_curve.png`
- [x] 保存 `environment.json`：Python、PyTorch、CUDA、cuDNN、GPU、Git 信息与实际源码 SHA-256
- [x] 自动生成固定 seed 的 `samples_final.png`
- [x] 周期采样前后保存/恢复 RNG，采样频率不再改变训练随机轨迹
- [x] 检测已有 output directory，防止误覆盖正式实验

### 2.2 Checkpoint 与恢复

- [x] checkpoint 保存 model、EMA、optimizer、GradScaler、LR scheduler
- [x] checkpoint 保存 Python/NumPy/PyTorch/CUDA RNG
- [x] checkpoint 保存 DataLoader generator 状态
- [x] 每个完整 epoch 更新 `ckpt/last.pt`，作为正式恢复点
- [x] 按配置保存 epoch 里程碑 checkpoint
- [x] mid-epoch checkpoint 明确标记，只用于调试
- [x] `--resume` 已实际接入训练流程

正式实验只从 `last.pt` 恢复。`--deterministic` 模式关闭 persistent workers，
使 epoch 边界恢复尽量可复现。

### 2.3 FID 协议修复

- [x] FID 真实数据关闭随机水平翻转
- [x] 用 `real_seed` 固定同一批真实样本
- [x] 严格输入 N 张真实图与 N 张生成图，不再出现 5056 vs 5000
- [x] 真实样本索引、生成 seed、checkpoint 与 FID 写入 JSON
- [x] EMA/raw 结果文件名包含采样 seed，避免覆盖

### 2.4 配置与服务器支持

- [x] `configs/cifar10_cosine.yaml`
- [x] `configs/mnist_smoke.yaml`
- [x] `requirements-experiment.txt`
- [x] `docs/SERVER_RUNBOOK.md`
- [x] `.gitignore` 忽略数据、缓存和 smoke 结果

### 2.5 已执行验证

- [x] 所有 Python 文件通过 `py_compile`
- [x] 四个核心模块自测通过
- [x] MNIST 端到端 smoke training 通过
- [x] deterministic + DataLoader generator 版本二次 smoke 通过（2026-08-06）
- [x] 生成 CSV、曲线、environment、checkpoint 和 sample grid
- [x] checkpoint 恢复测试：`global_step 2 → 3`
- [x] mock FID 测试：严格接收 5 real / 5 fake，固定索引无重复
- [x] 完整日志 smoke：1–10 章节、全部 CSV 字段、训练/FID 回填均通过
- [x] 唯一实验 ID 与完整可执行命令回归测试通过（`smoke_logging_v4`）
- [ ] 真实 FID 运行测试：留到服务器安装 `torch-fidelity` 后完成

本机额外发现：现有 `data/cifar-10-batches-py` 有 Windows 权限错误。服务器应重新
下载数据，不要复制这个已解压目录。

## 3. 下一步：服务器预检（当前阶段）

- [x] 租用实验服务器：NVIDIA GeForce RTX 4080 SUPER
- [x] 服务器底仓历史 commit 为 `2074018...`；实际代码通过 FileZilla 传输，不以该 commit 代表版本
- [x] 按 `SERVER_RUNBOOK.md` 创建环境
- [ ] 六组脚本启动时保存 `server-pip-freeze.txt`、源码清单及其 SHA-256 摘要
- [x] 验证 CUDA 可用、GPU 型号与设备信息
- [x] 运行四个模块自测：全部通过，无报错
- [x] 运行服务器端到端 smoke：通过，峰值显存约 400 MiB
- [x] 数据集自测通过
- [ ] 安装 FID 依赖并完成一次小样本真实 FID 测试
- [x] 用 CIFAR 配置 benchmark 100 steps，记录 step/s 与峰值显存

服务器环境记录（2026-08-06）：

| 项目 | 值 |
|---|---|
| OS | Linux 5.15.0-113, glibc 2.35 |
| Python | 3.12.3 (Anaconda) |
| PyTorch | 2.13.0+cu130 |
| CUDA runtime | 13.0 |
| cuDNN | 92000 |
| GPU | NVIDIA GeForce RTX 4080 SUPER |
| Git commit | `2074018...`（仅历史底仓；FileZilla 更新后不代表实际源码） |
| Smoke peak memory | ~400 MiB（仅轻量配置，不代表正式 CIFAR） |

CIFAR-10 100-step benchmark（fp16、batch size 128）：

| 项目 | 结果 |
|---|---:|
| 完成步数 | 100 |
| 稳态吞吐（step 20→100） | 6.098 step/s |
| 稳态吞吐（batch=128） | 780.6 images/s |
| 峰值 PyTorch allocated memory | 6662.94 MiB |
| Loss（首/末日志） | 1.056996 → 0.621028 |
| Grad norm（首/末日志） | 3.5882 → 2.1990 |
| fp16 scaler | 65536，100 steps 内未回退 |
| checkpoint | raw/EMA 均无 NaN/Inf；按预期为 mid-epoch |

结论：benchmark 门槛通过。正式及 pilot 的 batch size 固定为 128，不因剩余显存扩大
batch，以避免改变既定优化协议。终端末尾的 3.0 step/s 包含首次 CUDA/cuDNN 热身，
吞吐报告采用 CSV 时间戳计算的稳态值。

复现注意：用户使用 FileZilla 管理本机与服务器文件，不使用 Git 同步。旧 commit 不能作为
实际代码版本证据。正式运行改用两层指纹：每个 `environment.json` 自动计算训练源码
`source_sha256`，批处理另保存 `server-source-manifest.sha256` 及其摘要。

服务器兼容性记录：

- 2026-08-06：FID-20 首次运行在加载 checkpoint 时失败。
- 现象：PyTorch 2.13 默认 `torch.load(weights_only=True)`，拒绝 checkpoint 中的
  NumPy RNG state（`numpy._core.multiarray._reconstruct`）。
- 根因：本项目保存的是包含 model/optimizer/scaler/config/RNG 的完整可信训练状态，
  不是纯权重文件。
- 修复：新增统一的 `load_full_checkpoint()`，对本项目自产可信 checkpoint 显式使用
  `weights_only=False`；train resume、sample、evaluate 三个入口均已切换。
- 状态：本地兼容性测试通过；服务器通过 FileZilla 同步修复文件后运行。
- 安全边界：禁止用该入口加载来源不明或从互联网下载的 checkpoint。

修复后回归验证：

- [x] 含 NumPy RNG 的完整 checkpoint 成功加载
- [x] EMA `sample.py` 加载与生成成功
- [x] `train.py --resume` 成功从 global step 1 继续到 2
- [x] `train.py`、`sample.py`、`evaluate.py` 均使用同一加载入口

FID-20 第二次运行进展：

- [x] 服务器成功加载 EMA checkpoint，证明 PyTorch 2.13 兼容性修复生效
- [x] torch-fidelity 的标准 Inception-v3 权重已取得；下载包中保存了
  `weights-inception-2015-12-05-6726825d.pth`
- [ ] 尚未收到 FID-20 的结果文件，暂不能把真实 FID 管线标记为完成

通过门槛：无 NaN/OOM，checkpoint 可恢复，所有应有文件生成，能够完成一次小样本
FID。未通过前不启动任何 200-epoch 运行。

## 4. MNIST 基础档（决定统一在服务器运行）

运行：linear、T=1000、50 epoch、seed=42、fp32、EMA=0.9999。

- [x] 正式训练 50 epoch
- [x] 保存 loss curve
- [x] 保存 epoch 10/20/30/40/50 checkpoint
- [ ] 如报告需要严格的 epoch 对照，从上述 checkpoint 补生成相同 seed 网格；当前已有
  每 1000 step 的固定 seed 周期网格，但并不恰好对应指定 epoch
- [x] 保存最终 64 图网格
- [x] EMA/raw 相同 seed 对比
- [ ] 填写实验日志和至少 3 条真实 debugging 记录
- [x] 确认数字视觉可辨认

### 4.1 产出审查（2026-08-06）

产出目录：`runs/mnist_linear_s42`。

| 检查项 | 结果 |
|---|---|
| 完成度 | 50 epoch，23400 global steps |
| Loss | epoch mean：0.170418（epoch 1）→ 0.014711（epoch 50） |
| 稳定性 | `metrics.csv`/checkpoint 未发现 NaN 或 Inf，无 OOM 记录 |
| 训练耗时 | 2661.14 s（0.739 h） |
| 峰值显存 | 3791.65 MiB（PyTorch `max_memory_allocated`） |
| 最终样本 | 64 张，绝大多数可辨认，基础档视觉门槛通过 |
| Checkpoint | `final.pt` 与 `last.pt` 均为 epoch 49、step 23400、完整 epoch；model/EMA 权重均有限 |
| 复现信息 | 完整配置、命令、环境、源码 SHA-256、逐 step/epoch CSV 均已保存 |

已确认的提交产物：

- [x] `config.yaml`、`environment.json`
- [x] `metrics.csv`、`epoch_metrics.csv`、`loss_curve.png`
- [x] `samples_final.png`（8×8，共 64 张）与周期样本网格
- [x] `epoch_010/020/030/040/050.pt`、`last.pt`、`final.pt`
- [x] `experiment_log.md` 与覆盖模板字段的 `experiment_manifest.csv`

仍需处理的审查结论：

- 周期 EMA 样本在约 step 5000–12000 接近全黑，之后逐渐恢复，最终样本正常。
  raw/EMA 配对结果支持 `decay=0.9999` 在短训练中存在明显冷启动滞后：在 step 23400，
  初始随机模型的理论权重仍约为 `0.9999^23400 = 9.63%`。
- 相同 seed、batch size 和采样流程下，raw 网格的平均像素强度为 0.1276，EMA 为
  0.0594；灰度大于 0.10 的前景占比分别为 19.63% 和 11.09%。raw 笔画明显更粗，
  且 64 图网格中定性类别更多样，因此本次 MNIST 不支持“EMA 优于 raw”的假设。
- 最终网格中 `1`、`7` 较多，视觉检查不能证明类别覆盖充分；基础档只要求可辨认，
  后续分布实验再做定量分析。
- epoch 耗时约在 46 s 与 58 s 间交替，较慢的 epoch 包含周期采样开销。后续吞吐量
  benchmark 应关闭采样或使用纯训练 step 的 `steps_per_sec`，不能直接比较总 epoch 时间。
- `experiment_log.md` 已补充假设结论、现象和 raw/EMA baseline 对比；仍需由实验者
  填写姓名、至少 3 条带真实耗时的 debugging 记录和未来提醒。
- 下载目录含 Jupyter 自动生成的 `.ipynb_checkpoints` 副本；它不影响结果，但提交时
  不应把这些冗余副本作为正式产物。

## 5. CIFAR-10 预实验

控制变量相同，只改变 schedule；先各跑 5–10 epoch。

注意：CIFAR 使用 `drop_last=True`，每 epoch 为 390 steps；`decay=0.9999` 时，
训练 5/10 epoch 后初始模型
在 EMA 中的理论权重仍约为 82.2%/67.6%。因此短 pilot 必须同时检查 raw 权重，
不能因为 EMA 样本差就判定训练失败；200 epoch 主实验仍保持相同 EMA 配置。

- [ ] pilot-linear，seed=42
- [ ] pilot-cosine，seed=42
- [ ] 检查 loss、NaN、速度、显存和固定采样图
- [ ] 计算 FID-1000，仅用于筛查
- [x] 根据 benchmark 确定正式 batch size=128；两个 schedule 保持一致

执行决策（2026-08-06）：用户选择在 100-step benchmark 已通过的基础上跳过 pilot，
直接串行运行六个正式实验。风险是无法提前发现“数值稳定但生成质量不佳”的问题；
批处理因此采用失败即停、逐组完成校验和可恢复设计。

## 6. CIFAR-10 六个主实验

| ID | Schedule | Training seed | 状态 | FID-5000 raw | FID-5000 EMA |
|---|---|---:|---|---:|---:|
| L42 | linear | 42 | 训练完成，待 FID | | |
| L123 | linear | 123 | 训练完成，待 FID | | |
| L2026 | linear | 2026 | 训练完成，待 FID | | |
| C42 | cosine | 42 | 训练完成，待 FID | | |
| C123 | cosine | 123 | 训练完成，待 FID | | |
| C2026 | cosine | 2026 | 训练完成，待 FID | | |

固定：200 epoch、T=1000、effective batch=128、lr=2e-4、EMA=0.9999、
dropout=0.1、相同模型容量和数据增强。

### 6.1 数据量口径核查（2026-08-06）

| 数据集 | 官方 train split | 官方 test split | batch=128、`drop_last=True` 时每 epoch |
|---|---:|---:|---:|
| MNIST | 60000 | 10000 | 468 batches = 59904 张，末尾 96 张不进入该 epoch |
| CIFAR-10 | 50000 | 10000 | 390 batches = 49920 张，末尾 80 张不进入该 epoch |

- 项目直接使用 `torchvision.datasets.MNIST/CIFAR10(train=True)`，没有 `Subset`、切片或
  固定样本数参数；`DiffusionDataset.__len__` 原样返回底层数据集长度。
- CIFAR-10 的 50000 张是数据集官方训练划分，不是项目代码人为减少。
- DataLoader 开启 `shuffle=True`，所以 `drop_last` 丢弃的不是永远固定的 80/96 张；
  它只保证 batch 形状一致。六个主实验的 CIFAR 每 epoch 为 390 steps，200 epoch 为
  78000 steps，与批处理完成性校验一致。
- 训练不使用 test split；FID-5000 按作业协议从训练集固定抽取 5000 张真实样本，
  这属于评估样本数，不是训练数据量。

- [x] 保存 epoch 50/100/150/200 checkpoint
- [ ] 所有 EMA 模型计算固定协议 FID-5000
- [ ] linear/cosine 分别报告 training-seed mean ± std
- [ ] seed 42 的两种 schedule 完成 raw/EMA FID-5000
- [ ] 预算允许时六个模型均完成 raw/EMA

批量运行设施：

- [x] 新增 `scripts/run_cifar_six.sh`，顺序执行六组且任一失败立即停止
- [x] 使用 `flock` 防止重复启动两个 driver 写入相同 run 目录
- [x] FileZilla 工作流下生成确定的源码 SHA-256 清单，并复制到每个 run 目录
- [x] 支持 tmux 前台实时显示，同时 driver 总日志和六组独立日志落盘
- [x] 已完成的 `final.pt` 仅在 epoch=199、step=78000、seed 正确且 raw/EMA 全部有限时跳过
- [x] 中断时只从 epoch-complete `last.pt` 恢复；拒绝不明确的 partial run
- [x] 运行前检查 linear/cosine 除 schedule 与描述元数据外完全一致
- [x] 采用交错顺序：L42 → C42 → C123 → L123 → L2026 → C2026，减弱时间顺序混杂
- [x] 正式配置关闭 step checkpoint 与周期采样，保留每 epoch `last.pt`、
  epoch 50/100/150/200 checkpoint 和最终 64 图
- [x] 预计六组完整 checkpoint 约 21 GB；脚本要求启动前至少有 30 GiB 可用空间
- [x] 六组串行训练与自动完整性验证（用户于 2026-08-08 报告完成）

本地抽查已下载的 `linear-s123` 与 `cosine-s123`：两者均为 200 epoch、78000 steps，
epoch 50/100/150/200、final、last checkpoint 齐全，训练源码 SHA-256 均为
`ecabfcd0d733fd5fccefe0d37a2a25865c2384d8490cccee53d26f741ba639c8`；最终 epoch
mean loss 分别为 0.028798 与 0.053625。其余四组 checkpoint 留在服务器，评估脚本会
逐项验证所需文件和配置。

### 6.2 六组 FID 与里程碑采样设施（2026-08-08）

- [x] 新增 `scripts/evaluate_cifar_six.sh`：12 个 raw/EMA FID 串行执行、失败即停、合法结果跳过
- [x] FID 前预检六组 final 元数据、四个里程碑 checkpoint、seed/schedule 与共同训练源码指纹
- [x] 固定协议：5000 real / 5000 fake、batch=128（32 GB GPU）、sample seed=314159、
  real seed=271828、训练集关闭 augmentation
- [x] 每个 FID JSON 记录耗时、包版本、训练 seed/schedule/source SHA 与真实索引 SHA
- [x] 聚合器强制六组训练源码一致、12 次真实样本索引逐项完全一致
- [x] `utils/aggregate_fid.py` 输出 individual、summary、paired raw/EMA 的 CSV/JSON/Markdown
- [x] mean ± std 同时覆盖 linear/cosine × raw/EMA；std 为 3 个 training seed 的
  样本标准差（`ddof=1`）
- [x] `utils/sample_checkpoints.py` 从 epoch 50/100/150/200 checkpoint 回填固定 seed 的
  16 张 EMA 网格及逐图元数据，协议与原训练周期采样一致
- [x] Bash 语法、Python 编译、假数据12项聚合和已有样本元数据跳过测试通过
- [x] 服务器完成12项 FID 与三训练种子聚合（2026-08-09）
- [ ] 核查服务器是否已完成24张里程碑网格，并下载产物

正式 FID-5000 结果：linear raw 为 `27.2353 ± 2.2603`，linear EMA 为
`18.1821 ± 0.1610`；cosine raw 为 `491.0445 ± 136.9583`，cosine EMA 为
`217.4063 ± 89.0184`。linear EMA 跨种子稳定但尚未达到课程要求的 `≤15`；cosine
三种子均系统性失效，不能解释为普通随机波动。

cosine 失败诊断（2026-08-09）：最终训练 loss 有限且稳定，但样本网格混有黑/白纯色块
和彩色噪声。schedule 端点检查得到 `beta[999]=0.999`、`alpha[999]=0.001`、
`1/sqrt(alpha[999])=31.62`；同一标准高斯输入与 EMA checkpoint 的数值探针中，cosine
在 `t=999` 反推的 `x0_hat` 标准差为 114.63、最大绝对值为 514.70，99.45% 像素越出
训练数据的 `[-1,1]`。当前 sampler 直接使用 epsilon 均值公式且没有裁剪 `x0_hat`；
OpenAI Improved Diffusion 参考 sampler 默认先裁剪 `x0_hat` 再计算 posterior mean。
因此下一步先做采样端受控修复，不重训、不改 FID 定义，并把原始结果保留为失败案例。

采样端修复实现（2026-08-09）：

- [x] 检查用户新增的 `p_sample_correct`，修复未定义的 `x_t`、反推 `x0_hat` 的括号错误，
  以及 posterior mean 第二项误乘 `epsilon_pred` 的错误
- [x] 补全 `p_sample_correct` 的 epsilon → clipped x0 → posterior mean → sampling 数学注释
- [x] `p_sample_loop` 对 linear/cosine 统一调用 `p_sample_correct`，不存在 schedule 特判
- [x] 独立采样、训练/里程碑网格和 FID 均通过共同的 `p_sample_loop` 接入新采样器
- [x] sampler 固定标识为 `ddpm_clip_x0`；新 FID JSON、日志、汇总和网格使用独立名称，
  不覆盖未裁剪失败基线
- [x] FID 聚合器强制校验 `sampler=ddpm_clip_x0` 与 `clip_x0=true`
- [x] 添加 posterior mean/variance/随机项的公式级回归测试；Python 编译、采样自测和
  Bash 语法检查通过
- [x] 用户将 `nonzero_mask` 简化为按 `t[0]` 选择随机噪声；在正式采样循环“batch 内
  timestep 全相同”的约束下，单步 `t>0`、单步 `t=0` 和单个 batch 的完整反向链与
  原实现逐元素完全一致（最大绝对误差为 0）。上一版会在 `t=0` 额外抽取后乘零的噪声，
  因此多 batch 固定 seed 运行从第二批起具体图片不同，但目标分布与采样公式相同；当前
  写法更符合“最后一步不采样噪声”的算法描述
- [ ] 在服务器先生成 linear-s123/cosine-s123 的固定 seed EMA/raw 64 图做视觉闸门
- [x] 视觉闸门通过后，重跑六组 raw/EMA FID-5000 并生成新的 mean ± std

修正 sampler 后的正式 FID-5000（2026-08-10）：linear raw 为
`27.1876 ± 2.2892`，linear EMA 为 `18.1788 ± 0.1395`；cosine raw 为
`29.3622 ± 1.5276`，cosine EMA 为 `15.8441 ± 0.1749`。最佳单次结果为
cosine-s2026 EMA 的 `15.6964`。cosine EMA 相比未裁剪 sampler 的
`217.4063 ± 89.0184` 恢复到正常范围，且三个训练种子都一致，证明主要异常来自反推
`x0_hat` 后未裁剪造成的数值爆炸，而不是 cosine schedule 本身。linear EMA 几乎不变，
也符合 linear 末端放大较弱、原 sampler 较少越界的诊断。

当前还没有达到 `FID ≤ 15`：最佳单次仍差 `0.6964`，三种子均值差 `0.8441`；均值
差距约为跨训练种子标准差的 4.8 倍，因此不能通过更换正式评估 seed 或挑选最好训练 seed
来宣称达标。上述 12 项结果作为 200 epoch 主实验的最终受控结果保留，不覆盖、不重算。

## 7. 可解释性实验

- [ ] linear/cosine 的 beta、alpha_bar、log-SNR 曲线
- [ ] 同一 `x0`、同一 noise 的 forward corruption 网格
- [ ] 验证集 timestep-binned noise MSE
- [ ] 由预测噪声反推 `x0_hat`，画 reconstruction error vs log-SNR
- [ ] 同一 `xT` 的 reverse trajectory 与 `x0_hat` trajectory
- [x] VLB/bits-per-dim 与真实/生成 Inception feature PCA 设施
- [ ] 在服务器完成 cosine-s123 epoch 50/150/225 的正式 VLB/PCA 运行并分析结果
- [ ] CIFAR 分类器预测类别直方图、熵、置信度和 JS divergence
- [ ] Precision/Recall 区分 fidelity 与 coverage
- [ ] 生成图—训练集最近邻，检查记忆现象

## 8. 扩展实验

### 8.1 混合精度

- [ ] 同 GPU、同 seed、同样本数比较 fp32/fp16
- [ ] 报告 step/s、峰值显存、NaN、短期 FID，不用短跑结果推断最终 FID

### 8.2 采样步数

- [ ] 实现 DDIM；禁止直接让当前 DDPM sampler 跨步
- [ ] steps = 25/50/100/250/1000
- [ ] 报告 FID、总时间、images/s

### 8.3 深度补充

- [ ] posterior variance 与 beta sampling variance 对比
- [ ] Improved DDPM learned variance + hybrid loss；重点比较 50/100/250/1000 步的
  FID—采样耗时，而不是把它当作 full-1000-step FID 的首选修复
- [ ] importance-sampled VLB 仅作为 NLL/梯度方差研究；不得替代主实验的 uniform-t
  simplified MSE，也不以它作为冲击 FID≤15 的首选方案
- [ ] simplified MSE 与 ELBO-derived weighting（先在 MNIST）
- [ ] Min-SNR timestep weighting：先单 seed 筛查收敛速度和 FID，优于基线后再做三种子
- [ ] 移除 timestep embedding 的 MNIST 消融
- [ ] residual `epsilon - epsilon_hat` 随 log-SNR 的统计与 Q-Q 图
- [ ] characterization：训练/采样/FID 各阶段耗时拆解
- [ ] 调研并实验更优的 T/时间步选择方法（放在主实验之后）

### 8.4 FID≤15 后续路线（与六组主实验分开）

按成本和成功概率排序，所有后续运行写入新 run 目录：

1. [x] 在服务器筛查 cosine-s123 EMA 的 epoch 150/200 checkpoint，固定一套独立的
   FID-1000 screening seed；确认 200 epoch 是否已经越过最佳点。
2. [x] 以 cosine-s123 作为预先指定的 pilot（不选择当前最低 FID 的 s2026），从
   epoch 200 续训到 300；将后期学习率从恒定 `2e-4` 改为衰减方案，epoch
   225/250/275/300 保存 checkpoint。
3. [x] 用 FID-1000 只做 checkpoint 筛查，预先规定选择规则；只对选中的一个 checkpoint
   运行原协议 FID-5000，防止反复测试同一正式指标造成选择偏差。
4. [ ] pilot 若达到或明显优于 15.8441，再对 seed 42/2026 复现实验并报告 mean ± std；
   单 seed 达标只能称为追加结果，不能替代三种子主表。
5. [ ] 若续训仍不足，再进行一次受控重训：优先单独测试较低初始 LR 或更长训练；
   `T=4000 + learned variance + 3 ResBlocks + dropout=0.3` 属于一整套 Improved-DDPM
   recipe，必须作为独立扩展模型报告，不能归因于其中某一个因素。

禁止事项：不通过反复更换 FID 的生成 seed/真实子集 seed 来过线；不把像素空间距离称为
FID；不覆盖现有 200 epoch checkpoint 和 12 项正式结果。

后续实验设施完成（2026-08-10）：

- [x] 新增独立 pre-screen：cosine-s123 epoch 150/200、EMA 0.9999、FID-1000，
  screening sample/real seed 固定为 161803/141421，与正式 FID-5000 隔离
- [x] 新增 epoch 200→300 continuation 配置：LR 在 absolute step 78000 为 `5e-5`，
  cosine decay 到 step 117000 的 `5e-6`；epoch 225/250/275/300 保存 checkpoint
- [x] checkpoint 支持多 EMA 并向后兼容旧 `ema`：0.9999 续接旧 EMA，0.999 从
  epoch-200 raw 权重初始化，初始化来源随 checkpoint 保存
- [x] 续训中断后使用新目录 `last.pt` 恢复；LR 由 absolute global step 唯一确定，
  不会错误恢复旧主实验的恒定 `2e-4`
- [x] 新增 post-screen：4 checkpoints × 2 EMA = 8 个 FID-1000；校验共同真实子集并按
  预登记的最小 FID 规则生成唯一 `selection.json`
- [x] 正式脚本只能读取 `selection.json`，只评估一个 FID-5000 候选，并生成对应 64 图
- [x] Python 编译、四个 CLI 入口及 4 项 CPU 回归测试通过；本机 WSL Bash 服务无权限，
  Bash 语法检查列入服务器同步后的强制 preflight

续训实验结果（用户于 2026-08-11 报告）：FID-1000 预登记规则选择 epoch 225、
EMA `0.9999`；唯一正式 FID-5000 为 `14.8550`，达到课程 `FID ≤ 15` 目标。这是
cosine-s123 的单 seed follow-up，不能替代六组 200 epoch 主实验的三训练种子 mean ± std。
原正式结果保持不变。

为描述过最佳点后的训练动态，新增 `scripts/evaluate_cifar_continuation_posthoc.sh`：在完全相同的
5000/5000、sample seed 314159、real seed 271828、EMA 0.9999 协议下评估 epoch
250/275/300，并与 epoch 225 合并为曲线。后三项明确标记为 `posthoc`，不得重新挑选成
“正式结果”。脚本支持合法结果跳过、共同真实子集校验，并输出 CSV/JSON/Markdown。

## 9. 本机与服务器的实验边界

可以混用，但不能让“硬件”与“待比较超参”绑定：

- 本机：代码调试、画图、读取已保存特征、报告写作。
- 服务器：正式 MNIST、六个正式 CIFAR、所有最终 FID、EMA/raw、fp16/fp32 对比。
- linear 与 cosine 主实验必须在相同 GPU 型号、同一镜像和同一源码 SHA-256 下完成。
- 如果使用多台服务器，每种硬件上都应均衡分配两个 schedule，不能 linear 全在 A、
  cosine 全在 B。
- FID 必须统一在同一环境计算；不同 `torchmetrics/torch-fidelity` 版本不可混表。
- 吞吐量和显存比较必须在同一 GPU 上；不同机器的时间不能直接比较。

## 10. 报告骨架

1. 研究问题与贡献
2. DDPM 数学—代码映射
3. 实验协议与复现环境
4. MNIST 基础结果
5. CIFAR schedule 三种子结果
6. EMA、混合精度和采样效率
7. SNR/误差/分布可解释性
8. 失败案例、局限与结论

## 11. 当前唯一下一步

续训、multi-EMA、两阶段 screening、唯一正式 FID-5000 和 post-hoc checkpoint 曲线均已
完成；epoch 225 EMA 0.9999 正式结果为 `14.8550`，250/275/300 的 post-hoc 结果为
14.3369/14.4423/14.8098。脚本、文档、重要 run 日志、实验时间线、踩坑汇总和 8 页报告
大纲已整理。cosine-s123 epoch 50/150/225 的 VLB/bpd 与共享 Inception-PCA 设施已完成，
当前下一步是在服务器执行 `scripts/run_nll_pca_s123.sh`，核查结果后再把可解释性图表写入
报告；若算力和截止时间允许，再决定是否对 seed 42/2026 复现 continuation。复现前不得
把单 seed continuation 写成 mean ± std 结论。

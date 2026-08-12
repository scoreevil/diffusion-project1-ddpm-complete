# DDPM 项目踩坑记录

> 只记录真实发生的问题。每条按“现象—假设—验证—修复—教训”组织；耗时没有单独计时的，
> 不虚构分钟数。cosine 纯色块的完整数学推导见[专项记录](cosine的纯色问题.md)。

## 坑 1：标量数学函数不能直接处理 Tensor

- **现象**：cosine schedule 中 `math.cos(tensor)` 报错：`only one element tensors can be converted to Python scalars`。
- **最初假设**：怀疑 Tensor dtype 或 `linspace` 构造错误。
- **验证**：`math.cos` 面向 Python 标量，而 `t` 是长度 T 的 Tensor；错误发生在进入后续 schedule 计算前。
- **修复**：改用 `torch.cos`，并保持中间 schedule 计算为 float64，最终注册 buffer 前转 float32。
- **耗时**：未单独计时，超过 5 分钟。
- **教训**：公式中的同名函数不代表相同计算接口；向量化数学必须使用框架算子。

## 坑 2：FID 首次下载 Inception 权重，看似“多余且卡住”

- **现象**：torch-fidelity 第一次运行下载约 91 MB Inception 权重，网络慢；同时生成 5000 张图期间很久不打印新行。
- **最初假设**：考虑去掉特征网络、直接对像素计算“FID”，或怀疑残留 JSON 让程序卡死。
- **验证**：标准 FID 定义在 Inception 特征空间；缓存文件是必要依赖。`nvidia-smi` 显示 GPU utilization 100%、功耗接近上限，说明程序仍在执行 1000-step 反向采样。中间 JSON 不参与当前生成循环。
- **修复**：等待并缓存官方权重；保留标准 Inception FID；增加生成进度日志和结果协议 JSON，合法结果可跳过。
- **耗时**：下载与多轮排查未单独计时，显著超过 5 分钟。
- **教训**：像素 Frechet 距离不能冒充 FID；判断长任务是否卡死要看进程、GPU 利用率和日志，而不是只看输出间隔。

## 坑 3：`OMP_NUM_THREADS` 非整数与“显存低就一定能提速”

- **现象**：出现 `libgomp: Invalid value for environment variable OMP_NUM_THREADS`；FID batch 增大后显存仍低，但 GPU 风扇 93%、利用率 100%。
- **最初假设**：怀疑上一次中间文件未清干净，或认为继续把 batch 提到 1024 能线性加速。
- **验证**：libgomp 错误来自环境变量值格式；GPU 已计算饱和，显存只是容量指标，不代表算力空闲。反向扩散还包含 1000 个串行时间步。
- **修复**：显式设置 `OMP_NUM_THREADS=8`、`MKL_NUM_THREADS=8`；FID batch 在统一协议下测试后固定，不用显存占用单独判断吞吐。
- **耗时**：多档 batch 与状态观察未单独计时，超过 5 分钟。
- **教训**：显存、GPU utilization、功耗和吞吐必须联合判断；批大小也是评测可复现协议的一部分。

## 坑 4：cosine schedule 纯色块与数百 FID

- **现象**：未裁剪 sampler 下 cosine raw/EMA FID 达 `491.0445 ± 136.9583` / `217.4063 ± 89.0184`，样本出现黑白纯色块和彩色噪声；linear 正常。
- **最初假设**：依次怀疑 cosine beta 公式、模型训练、FID 网络和 checkpoint。
- **验证**：训练 loss 有限；`t=999` 的 `x0_hat` 标准差 114.63、最大绝对值 514.70，99.45% 像素越界。数学上预测误差被 `1/sqrt(SNR_t)` 放大。
- **修复**：每步反推并 clip `x0_hat`，再按 posterior mean 公式采样；两个 schedule 统一接入。cosine EMA 恢复为 `15.8441 ± 0.1749`，linear 基本不变。
- **耗时**：数值探针、公式复核和 12 项 FID 重评，显著超过 5 分钟。
- **教训**：只在某个 schedule 暴露的错误未必是 schedule 错；必须保存失败基线并做单因素受控修复。

![Sampler correction](figures/sampler_fix_fid.png)

## 可直接写入报告的三条总教训

1. 数学正确性要检查中间变量的尺度，而不只检查最终 shape 和 loss。
2. 评测协议属于实验变量：特征网络、真实子集、生成 seed、batch size 和 sampler 都要记录。
3. 失败结果不删除；保留失败基线、单因素修复和 post-hoc 标签，才能形成可信的因果叙事。

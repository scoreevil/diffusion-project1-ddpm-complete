# 踩坑专项：cosine schedule 纯色块与 `x0_hat` 数值爆炸

> 发生时间：2026-08-09。状态：已修复并完成三训练种子重评。失败结果保留在
> `runs/cifar10_fid_summary/`，修复结果保留在
> `runs/cifar10_fid_summary_ddpm_clip_x0/`。

## 异常现象

cosine schedule预测出现纯色块问题，FID相较linear暴涨

![Linear sampler output](../runs/cifar10_linear_s123/samples_final.png)

![Cosine sampler failure](../runs/cifar10_cosine_s123/samples_final.png)

(上图为Linear，下图为cosine)

**FID 数值**

| Schedule | Weights |  FID-5000 mean ± std |         Min |         Max |
| -------- | ------- | -------------------: | ----------: | ----------: |
| linear   | raw     |     27.2353 ± 2.2603 |     25.5432 |     29.8022 |
| linear   | ema     | **18.1821 ± 0.1610** | **18.0567** | **18.3636** |
| cosine   | raw     |  491.0445 ± 136.9583 |    340.2022 |    607.6061 |
| cosine   | ema     |   217.4063 ± 89.0184 |    159.1435 |    319.8750 |



## 原因分析

**直接原因：预测得到的x0像素值过大，被clip到[-1,1]后全部消失，变成纯色块**

实测 cosine EMA checkpoint 在 `t=999`：

- `x̂₀` 标准差：114.63
- 最大绝对值：514.70
- 99.45% 像素超出训练范围 `[-1,1]`

### 为什么“预测得到的x0像素值过大”

前向过程为：
$$
x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon​
$$
设模型预测：\[ \hat\epsilon=\epsilon+\delta \]

其中 \(\delta\) 是噪声预测误差。反推 \(x_0\)：
$$
\hat x_0= \frac{x_t-\sqrt{1-\bar\alpha_t}\hat\epsilon} {\sqrt{\bar\alpha_t}}
$$
代入 \(x_t\) 和 \(\hat\epsilon\)：
$$
\begin{aligned} \hat x_0 &= \frac{ \sqrt{\bar\alpha_t}x_0+ \sqrt{1-\bar\alpha_t}\epsilon- \sqrt{1-\bar\alpha_t}(\epsilon+\delta) }{ \sqrt{\bar\alpha_t} }\\ &= x_0- \sqrt{\frac{1-\bar\alpha_t}{\bar\alpha_t}}\delta \end{aligned}
$$
因此：
$$
\boxed{ \hat x_0-x_0 = -\sqrt{\frac{1-\bar\alpha_t}{\bar\alpha_t}}\delta }
$$
也就是：
$$
\text{\(x_0\) 误差放大倍数} = \frac{1}{\sqrt{\mathrm{SNR}_t}}
$$
当 SNR 接近 0 时，哪怕 \(\epsilon\) 只预测错一点，\(\hat x_0\) 也可能爆炸。

这不影响训练，因为训练时都是用同样大小的\(\epsilon\)误差（这是训练目的），但是：
$$
|\hat x_0-x_0\|^2 = \frac{1-\bar\alpha_t}{\bar\alpha_t} \|\hat\epsilon-\epsilon\|^2
$$
即便噪声没事，原图的预测还受到一个信噪比的制约。

### 代入数值计算

cosine schedule 在 \(t=999\)：
$$
\bar\alpha_{999}\approx2.43\times10^{-9}
$$
所以：
$$
\sqrt{\frac{1-\bar\alpha_{999}}{\bar\alpha_{999}}} \approx \frac{1}{\sqrt{2.43\times10^{-9}}} \approx 20291
$$
也就是说，噪声预测误差 \(\delta=0.01\)，就可能带来：
$$
|\hat x_0-x_0|\approx203
$$
而真实图像的范围只有 \([-1,1]\)。

linear 在 \(t=999\)：
$$
\beta_{999}=0.02,\qquad \alpha_{999}=0.98,\qquad \bar\alpha_{999}\approx4.04\times10^{-5}
$$
反向均值对噪声误差的放大系数为：
$$
\frac{0.02} {\sqrt{0.98}\sqrt{1-4.04\times10^{-5}}} \approx0.0202
$$


## 问题修正

**修改前核心代码片段：采样函数**

```python
# ============================================================================
# TODO 5: 实现 p_sample（单步反向采样）——生成阶段用
# ============================================================================
@torch.no_grad()
def p_sample(
    model: nn.Module,
    xt: torch.Tensor,
    t: torch.Tensor,
    schedule: DDPMSchedule,
) -> torch.Tensor:
    """
    DDPM 单步反向采样：x_t → x_{t-1}

    数学：
        ε̂ = ε_θ(x_t, t)
        μ̂ = (1/√α_t) · ( x_t - β_t/√(1-ᾱ_t) · ε̂ )
        x_{t-1} = μ̂ + σ_t · z,    z ~ N(0,I) if t > 0 else 0

    其中 σ_t² 可选 β_t（DDPM 默认）或 \tilde β_t（posterior_variance）。
    本实现使用 \tilde β_t（理论更优，工程也更稳）。

    Args:
        model: ε_θ
        xt: shape (B, C, H, W)
        t: shape (B,) 的时间步（所有元素相同，即当前 step）
        schedule: DDPMSchedule

    Returns:
        x_{t-1}: shape (B, C, H, W)

    提示：
        - 三个关键系数：sqrt_recip_alpha, betas, sqrt_one_minus_alpha_bar
        - 用 extract 把它们 reshape 成 (B,1,1,1)
        - 噪声项的方差用 posterior_variance（也可以用 betas，差异不大）
        - 注意 t=0 时**不加随机扰动**（最后一步无需采样）
    """
    # >>> 在这里写你的代码（约 8-12 行） <<<
    epsilon_pred = model(xt, t) # 预测噪声
    miu = (
        extract(schedule.sqrt_recip_alpha, t, xt.shape) *
        (xt - extract(schedule.betas, t, xt.shape) * epsilon_pred /
        extract(schedule.sqrt_one_minus_alpha_bar, t, xt.shape))
    ) # 计算后验均值
    tilde_beta = extract(schedule.posterior_variance, t, xt.shape) # 计算后验方差
    # 采样噪声项,batch内所有元素相同,用第一个元素判断
    if t[0] > 0:
        noise = torch.randn_like(xt)
    else:
        noise = torch.zeros_like(xt)
    x_t_minus_one = miu + torch.sqrt(tilde_beta) * noise
    # >>> 结束 <<<
    return x_t_minus_one
```

**修正**

在每个反向步骤中：
$$
\hat x_0= \frac{x_t-\sqrt{1-\bar\alpha_t}\hat\epsilon} {\sqrt{\bar\alpha_t}}
$$
然后：
$$
\hat x_0\leftarrow\operatorname{clip}(\hat x_0,-1,1)
$$
再计算：
$$
\mu_\theta = \tilde\mu_t(x_t,\hat x_0) = c_{1,t}\hat x_0+c_{2,t}x_t
$$
这样做本质是利用了 数据一定落在[-1,1]内 这个后验，所以理想情况下clip不会改变任何值，工程上可理解为**对模型估计的强行约束**

**修正后代码片段（保留了原来的代码，在下面新加了函数）**

```python
@torch.no_grad()
def p_sample_correct(
    model: nn.Module,
    xt: torch.Tensor,
    t: torch.Tensor,
    schedule: DDPMSchedule,
) -> torch.Tensor:
    """
    带 x_0 约束的 DDPM 单步反向采样：x_t → x_{t-1}。

    数学：
        ε̂ = ε_θ(x_t, t)
        x̂_0 = (x_t - √(1-ᾱ_t) · ε̂) / √ᾱ_t
        x̂_0^clip = clip(x̂_0, -1, 1)

        c_{1,t} = β_t √ᾱ_{t-1} / (1-ᾱ_t)
        c_{2,t} = √α_t (1-ᾱ_{t-1}) / (1-ᾱ_t)
        μ̂ = c_{1,t} · x̂_0^clip + c_{2,t} · x_t

        x_{t-1} = μ̂ + √β̃_t · z,
        z ~ N(0,I) if t > 0 else 0

    其中 β̃_t 是 posterior_variance。理想预测下 x̂_0 已位于训练数据的
    [-1,1] 支持范围，clip 不改变结果；有限模型下它用于抑制低 SNR 时间步的
    x_0 预测误差放大。linear 与 cosine schedule 均使用此实现，以保持评测协议一致。

    Args:
        model: ε_θ
        xt: shape (B, C, H, W)
        t: shape (B,) 的时间步
        schedule: DDPMSchedule

    Returns:
        x_{t-1}: shape (B, C, H, W)
    """
    epsilon_pred = model(xt, t)
    x0_pred = predict_x0_from_noise(xt, t, epsilon_pred, schedule)
    x0_pred = torch.clamp(x0_pred, -1, 1)
    miu = (
        extract(schedule.posterior_mean_coef1, t, xt.shape) * x0_pred
        + extract(schedule.posterior_mean_coef2, t, xt.shape) * xt
    )
    tilde_beta = extract(schedule.posterior_variance, t, xt.shape)
    if t[0] > 0:
        noise = torch.randn_like(xt)
    else:
        noise = torch.zeros_like(xt)
    return miu + torch.sqrt(tilde_beta) * noise
```

## 修复后的受控结果

修复没有重训模型，也没有改变 FID 的 Inception 网络、5000/5000 样本数、真实子集或
随机 seed；唯一变化是 linear/cosine 统一改用 `ddpm_clip_x0` sampler。

| Schedule | Weights | 修复前 FID | 修复后 FID |
|---|---|---:|---:|
| linear | raw | 27.2353 ± 2.2603 | 27.1876 ± 2.2892 |
| linear | EMA | 18.1821 ± 0.1610 | 18.1788 ± 0.1395 |
| cosine | raw | 491.0445 ± 136.9583 | 29.3622 ± 1.5276 |
| cosine | EMA | 217.4063 ± 89.0184 | **15.8441 ± 0.1749** |

![修复前后 FID](figures/sampler_fix_fid.png)

linear 几乎不变，而 cosine 从系统性失效恢复到正常范围。这一对照说明根因不是“cosine
模型没学会”，而是旧 sampler 的数值缺陷只在更极端的最低 SNR 端被充分放大。

## 最终教训

1. loss 有限只能排除明显训练崩溃，不能证明 reverse sampler 正确。
2. 检查扩散模型要记录 `x_t`、`epsilon_hat`、`x0_hat` 的分位数和越界率。
3. 修 bug 时两个 schedule 必须走同一代码路径，否则 schedule 对比失去严谨性。
4. 失败 FID 与失败网格应保留，它们是报告中最有解释力的受控基线。

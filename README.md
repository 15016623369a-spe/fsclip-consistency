# FSCLIP V2：基于类别自适应一致性约束的 CLIP 少样本图像分类

> **一句话概览**：在冻结的 OpenAI CLIP ViT-B/16（仅训练 4 × 512 = **2,048** 个共享文本提示参数）上，根据基础类训练图相对冻结手工提示的原图级经验可靠性，动态分配每个基础类的文本一致性约束权重；在相同参数量、相同训练预算与相同平均约束强度（$\lambda_0 = 8$）下，通过六组严格配对对照、类别配对 Bootstrap 与独立数据集验证，检验该方法能否缓解低可靠基础类的性能损失并维持未见新类的迁移能力。

**目录**
1. [研究动机与核心结论（TL;DR）](#1-研究动机与核心结论tldr)
2. [可视化结果速览](#2-可视化结果速览)
3. [方法原理与防泄漏设计](#3-方法原理与防泄漏设计)
4. [完整实验结果](#4-完整实验结果)
5. [快速上手与一键复现](#5-快速上手与一键复现)
6. [仓库结构与测试清单](#6-仓库结构与测试清单)
7. [局限性与审慎边界](#7-局限性与审慎边界)

---

## 1. 研究动机与核心结论（TL;DR）

### 为什么做 V2？
在 Base-to-New 少样本泛化任务中，只用前一半类别（Base）的 $K$-shot 图像微调文本提示，再迁移到从未见过的新类（New）：
- **无约束 CoOp（$\lambda = 0$）**：基础类拟合强，但文本特征大幅偏离原始 CLIP，导致新类准确率明显下滑。
- **V1 固定一致性约束（$\lambda = 8$，所有基础类等权）**：拉回新类迁移能力，但对冻结 CLIP 本身识别就很弱的基础类施加同样强的锚点约束，会导致这些弱类基础准确率大幅受损（在 Flowers102 低可靠类 $r < 0.5$ 上相对 CoOp 均值下降 **−13.02 ± 4.88 pp**）。

**V2 的唯一主改动**：训练前仅利用基础类训练图与冻结手工锚点估计每个基础类的原图级经验可靠性 $r_c \in [0, 1]$，通过均值归一化权重 $w_c = (\varepsilon + r_c) / \overline{(\varepsilon + r)}$（预先固定 $\varepsilon = 0.1, \lambda_0 = 8$），降低不可靠基础类的锚点拉扯、维持高可靠基础类的语义锚定，且**严格保持全部基础类的平均约束系数为 1**。

### 核心实测结论（两个数据集分开报告）

| 研究阶段 | 数据集与配置 | 核心观测 | 审慎判读 |
|---|---|---|---|
| **第一阶段**<br>（提出假设） | **Oxford Flowers102**<br>官方划分，`K=4`，seeds 1/2/3，30 轮 | `adaptive` 均值 HM **81.52 ± 0.53%**，高于 `fixed`（81.12%）、`shuffled`（80.74%）、`fusion`（79.87%）、`coop`（79.01%）与 `zero`（74.38%）。低可靠组（$r < 0.5$）相对 `fixed` 恢复 **+3.19 ± 1.71 pp**（3/3 种子为正），且新类未下滑（+0.11 pp）。 | 机制对照 `adaptive - shuffled` 在 3/3 种子上 HM 为正（+0.78 pp，Base 95% CI `[+0.16, +3.58]`），但 `adaptive - fixed`（`[-0.31, +1.15]`）与 `adaptive - shuffled`（`[-0.06, +1.83]`）的 HM 95% 类别 Bootstrap 区间均跨零，**不能声称统计显著或全面领先**。 |
| **第二阶段**<br>（锁定方法后独立验证） | **Oxford-IIIT Pet**<br>官方划分，`K ∈ {1, 4, 8}`，seeds 1/2/3，30 轮 | 冻结 CLIP 在 Pets 上零样本 Base 已高达 **91.33%**（New **97.15%**），K=4/8 下每种子仅 0–1 个基础类满足 $r < 0.5$。`adaptive - fixed` 为 +0.08 / −0.05 / −0.05 pp，95% 区间全跨零。 | **负结果 / 无差异**：在冻结模型本身高度可靠的域上，固定约束几乎无基础类代价，自适应权重退化近均匀，未优于 `fixed`、`shuffled` 或零样本+CoOp 等权融合 `fusion`。 |

> **总体判断**：类别自适应一致性约束的作用具有明显的**可靠性异质性依赖**——仅当冻结 CLIP 在基础类上存在大量弱类时，降低不可靠锚点权重才能有效缓冲弱类基础准确率损失；在冻结模型已经高度可靠的域上，收益消失。

---

## 2. 可视化结果速览

以下三张诊断图均由 `analyze_adaptive.py` 直接从第一阶段（Flowers102, K=4, seeds 1/2/3）的逐图预测文件 `predictions.csv` 与 `class_weights.csv` 自动生成：

| 逐种子配对 HM 与配对差值 | 类别训练可靠性 $r_c$ vs Base 变化（`adaptive - fixed`） |
|---|---|
| ![Paired HM across seeds and paired deltas](outputs/v2/flowers102_k4/fig_paired_hm.png) | ![Reliability vs Base accuracy change](outputs/v2/flowers102_k4/fig_reliability_vs_base_delta.png) |

<p align="center">
  <img src="outputs/v2/flowers102_k4/fig_base_new_tradeoff.png" alt="Base vs New accuracy trade-off" width="68%" />
</p>

- **左上（配对 HM）**：`adaptive` 在全部 3 颗种子上均高于随机打乱对照 `shuffled`（+1.42 / +0.27 / +0.67 pp），在 2/3 种子上高于 `fixed`，且跨种子方差最小（±0.53%）。
- **右上（可靠性散点）**：恢复幅度最显著的类别集中在左侧 $r_c = 0$ 的低可靠基础类（多个类别提升 +4 pp 至 +15 pp），而右侧 $r_c \ge 0.5$ 类别整体接近零变化。
- **下方（Base / New 权衡）**：`adaptive` 位于 HM > 81% 的前沿最右侧，兼顾基础类恢复与新类保持，同时误差棒明显收窄。

---

## 3. 方法原理与防泄漏设计

### 3.1 参数范围与原图级可靠性权重

保持 CLIP ViT-B/16 的图像编码器、文本编码器、投影层与温度系数全部冻结；仅优化共享上下文矩阵 `PromptLearner.ctx`（初始化为 `"a photo of a"`，4 × 512 = **2,048** 个可训练参数），文本编码器保留向 `ctx` 的梯度回传。

训练前在 `torch.no_grad()` 下，**仅传入基础类训练特征** $X \in \mathbb{R}^{N \times V \times D}$、基础类训练标签 $y \in \{0,\dots,C-1\}^N$ 与冻结手工提示特征 $A \in \mathbb{R}^{C \times D}$（如 `"a photo of a {}, a type of flower."`）：

1. **原图级判定（不重复计数增强视图）**：对 $X$ 与 $A$ 沿最后一维 L2 归一化，计算每个视图与全部 $C$ 个基础类锚点的余弦相似度；在同一张原图内先对 $V$ 个视图取均值，再对类别取 `argmax`（并列按固定类别索引取首个最大值）。每张原图只产生 1 次判定。
2. **均值归一化权重与目标函数**（主实验预先固定 $\varepsilon = 0.1, \lambda_0 = 8$）：

```text
r_c = s_c / n_c                       # 第 c 类原图命中率（n_c 为原图数，非视图数）
u_c = ε + r_c                         # 平滑原始权重（全类相等或全错时均严格正）
w_c = u_c / mean_j(u_j)               # 均值归一化，保证 mean_c(w_c) = 1
λ_c = λ₀ × w_c                        # 第 c 类等效一致性系数
d_c = 1 − cosine(t_c, a_c)            # 学习提示与冻结锚点的余弦距离
L   = CE(logits, y) + λ₀ × mean_c(w_c × d_c)
```

> **手算验收示例**（已纳入自动化单元测试，FP32 误差 < 1e−6）：3 类各 4 张原图，命中数为 `[0, 2, 4]`、$\varepsilon = 0.1$ 时，权重精确为 `[1/6, 1, 11/6]`；若各类余弦距离为 `[0, 1, 2]`，加权一致性损失精确为 `14/9`。全类可靠性相等（含全 0 命中）时，权重恒为全 1。

### 3.2 六组严格配对对照

所有方法在同一随机种子下共享完全相同的支持集样本、增强视图、初始化参数、批次顺序、每轮视图选择与优化步数：

| 方法 ID | 训练与推理方式 | 验证目的 |
|---|---|---|
| `zero` | 冻结 CLIP 手工提示，不训练（评估一次后确定性复用） | 原始零样本能力基线 |
| `coop` | $\lambda = 0$，仅交叉熵损失 | 无约束提示适配基线 |
| `fixed` | $\lambda = 8$，均匀权重 $w_c \equiv 1$ | 核心比较对象（V1 固定约束） |
| `adaptive` | $\lambda = 8, \varepsilon = 0.1$，基础类原图级可靠性权重 | **唯一主方法（V2）** |
| `shuffled` | $\lambda = 8$，使用独立 CPU 生成器（种子 `10000 + seed`）打乱同种子自适应权重 | **机制对照（H2）**：检验收益是否依赖可靠性与类别的正确对应 |
| `fusion` | 同候选空间内 `0.5 * logits(zero) + 0.5 * logits(coop)`（softmax 前相加） | 检查无需一致性训练的简单融合能否达到同等效果 |

### 3.3 工程防泄漏与可复现保障

- **训练/测试物理隔离**：`run_adaptive.py` 阶段一训练时设置 `load_test=False`，绝不读取或编码测试图像；全部种子训练并原子保存检查点后，阶段二再统一加载检查点评测测试集。
- **不消费训练随机数流**：`shuffled` 的权重置换采用独立 `torch.Generator(device="cpu")`（种子 `10000 + seed`）；单图增强通过 `SHA-256(aug_seed | stable_image_id | view_idx)` 结合 `torch.random.fork_rng` 派生，彻底脱离进程随机化的 Python `hash()`，不受图片加载顺序或冷/热缓存影响。
- **防篡改与断点续跑**：每次运行生成覆盖数据划分、主干权重 SHA-256、类名顺序、增广与超参的配置指纹 `config_fingerprint`；V2 缓存自带元数据校验且与旧缓存隔离；临时文件写完后原子替换；`analyze_adaptive.py --verify` 强制从 `predictions.csv` 逐图复算全部指标，任何缺失方法、重复图片或篡改指标都会立即报错。

---

## 4. 完整实验结果

所有数值均由 `analyze_adaptive.py --verify` 从原始 `predictions.csv`、`class_weights.csv` 与 `timings.json` 离线复算；跨种子标准差统一采用样本标准差（`ddof=1`），类别配对 Bootstrap 采用 `B = 10,000, seed = 42`（每次抽样在全部方法与种子间共享同一组抽样类别，反映固定模型对测试类别构成的敏感性）。

### 4.1 第一阶段：Oxford Flowers102（官方划分，K=4，seeds 1/2/3）

- **数据规模**：官方 `setid.mat` 划分，前 51 类 Base / 后 51 类 New；训练 204 张（每类 4 张）、基础类验证 204 张、基础类测试 2,473 张、新类测试 3,676 张。
- **训练超参**：ViT-B/16，8 个缓存增强视图，FP32，batch size 32，30 轮（210 步/方法/种子），SGD（动量 0.9、权重衰减 5e−4，第 1 轮 1e−5 预热，随后 2e−3 余弦退火）。
- **完整审计报告**：[outputs/v2/flowers102_k4/report.md](outputs/v2/flowers102_k4/report.md)

| 方法 | Base (%) | New (%) | HM (%) | Macro-Base (%) | Macro-New (%) | Macro-HM (%) | 单种子训练(s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `zero` | 71.29 | 77.75 | 74.38 | 68.95 | 78.24 | 73.30 | 0.00 |
| `coop` | 89.47 ± 1.55 | 70.76 ± 3.24 | 79.01 ± 2.60 | 90.81 ± 0.51 | 70.28 ± 2.69 | 79.22 ± 1.91 | 139.90 |
| `fixed` | 87.55 ± 2.35 | 75.60 ± 0.86 | 81.12 ± 1.16 | 87.12 ± 1.56 | 75.04 ± 0.88 | 80.62 ± 0.78 | 146.37 |
| `adaptive` | **88.33 ± 1.71** | **75.71 ± 0.98** | **81.52 ± 0.53** | **88.17 ± 1.76** | 75.09 ± 0.97 | **81.09 ± 0.36** | 147.36 |
| `shuffled` | 86.67 ± 2.71 | 75.59 ± 0.62 | 80.74 ± 1.11 | 86.55 ± 3.02 | 74.97 ± 0.46 | 80.33 ± 1.36 | 144.15 |
| `fusion` | 84.73 ± 0.87 | 75.54 ± 1.09 | 79.87 ± 0.73 | 84.22 ± 1.02 | **75.62 ± 1.19** | 79.68 ± 0.44 | 0.00 |

**关键配对差值（百分点）与反证审计：**

| 配对比较 | ΔBase (pp) | ΔNew (pp) | ΔHM (pp) | ΔHM 95% 类别 Bootstrap | ΔMacro-HM (pp) | 逐种子 HM 方向 |
|---|---:|---:|---:|---:|---:|---|
| `adaptive - fixed` | +0.78 ± 1.36 | +0.11 ± 0.27 | +0.40 ± 0.65 | [−0.31, +1.15] | +0.47 ± 0.44 | +2 / −1（+1.11, −0.14, +0.22） |
| `adaptive - shuffled` | +1.66 ± 1.76 | +0.12 ± 0.41 | +0.78 ± 0.59 | [−0.06, +1.83] | +0.76 ± 1.01 | +3 / −0（+1.42, +0.27, +0.67） |
| `adaptive - coop` | −1.15 ± 2.19 | +4.95 ± 4.18 | +2.51 ± 2.91 | [+0.15, +4.85] | +1.87 ± 1.90 | +2 / −1 |
| `adaptive - fusion` | +3.60 ± 0.85 | +0.16 ± 1.97 | +1.65 ± 0.97 | [−0.10, +4.14] | +1.42 ± 0.31 | +3 / −0 |
| `shuffled - fixed` | −0.88 ± 0.42 | −0.01 ± 0.44 | −0.39 ± 0.07 | [−0.95, +0.16] | −0.30 ± 0.58 | +0 / −3 |

- **可靠性分组诊断（类别等权，仅诊断不调参）**：
  - 低可靠组（$r < 0.5$，三颗种子分别含 15、16、11 类）：`fixed - coop` 为 **−13.02 ± 4.88 pp**；`adaptive - fixed` 恢复 **+3.19 ± 1.71 pp**（三颗种子依次 +5.13 / +1.89 / +2.55 pp，提升/下降类数分别为 +9/−3、+8/−5、+5/−2）；`adaptive - shuffled` 为 **+5.54 ± 5.89 pp**。
  - 其余组（$r \ge 0.5$，分别含 36、35、40 类）：`adaptive - fixed` 为 +0.23 ± 0.16 pp，几乎无负面副作用。
- **逐类留一敏感性（LOCO）**：逐一移除任意单类测试样本后，`adaptive - fixed` 的 HM 差值范围为 **[+0.22, +0.53] pp**，符号翻转 **0 次**（贡献最大类为 `base/cape flower`，移除后 ΔHM 变化 −0.18 pp）。
- **计算与缓存开销**：可训练参数 **2,048** / 冻结主干 149,620,737；冷启动特征编码 319.92s，后续缓存命中 0.000s；权重估计每种子仅 **0.29s**（几乎零额外开销）。

### 4.2 第二阶段：Oxford-IIIT Pet（锁定方法后的独立验证，分开报告）

> **方法锁定声明**：Oxford Flowers102 已用于提出 H1/H2 假设；Oxford-IIIT Pet 在锁定全部公式与超参数（$\lambda_0 = 8, \varepsilon = 0.1, \text{epochs}=30$）后一次性独立评测，未做任何针对 Pets 的调参。完整报告见 [pets_k1](outputs/v2/pets_k1/report.md)、[pets_k4](outputs/v2/pets_k4/report.md)、[pets_k8](outputs/v2/pets_k8/report.md)。

| K | `zero` HM | `coop` HM | `fixed` HM | `adaptive` HM | `shuffled` HM | `fusion` HM | `adaptive - fixed` ΔHM (95% CI) | `adaptive - shuffled` ΔHM (95% CI) | $r<0.5$ 类数/19 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 94.15 | 94.93 ± 0.52 | 95.38 ± 0.12 | 95.46 ± 0.15 | 95.42 ± 0.13 | **95.67 ± 0.30** | +0.08 [−0.10, +0.26] | +0.04 [−0.07, +0.14] | [5, 3, 3] |
| 4 | 94.15 | 95.40 ± 0.35 | **96.11 ± 0.03** | 96.05 ± 0.06 | 96.08 ± 0.08 | 96.04 ± 0.13 | −0.05 [−0.13, +0.01] | −0.03 [−0.09, +0.04] | [0, 0, 1] |
| 8 | 94.15 | 95.62 ± 0.27 | 96.13 ± 0.15 | 96.08 ± 0.11 | 96.14 ± 0.16 | **96.17 ± 0.14** | −0.05 [−0.12, +0.02] | −0.05 [−0.14, +0.03] | [0, 1, 1] |

- **负结果 / 无差异解释**：Pets 上冻结 CLIP 的零样本能力已非常强（Base 91.33%，New 97.15%），K=4/8 下几乎没有 $r < 0.5$ 的弱类，均匀约束 `fixed` 相对 `coop` 不存在基础类下降（K=4 为 +0.05 pp，K=8 为 0.00 pp），自适应权重退化近 1，因此三者不可区分；并且简单 50/50 logits 融合 `fusion` 在 K=1 与 K=8 下反超所有提示一致性方法。

---

## 5. 快速上手与一键复现

### 5.1 安装依赖与运行全部 32 项自动化测试

推荐使用 Python 3.10（macOS Apple Silicon MPS 或 Linux x86-64 CUDA/CPU），依赖版本锁定见 [requirements.txt](requirements.txt)：

```bash
python -m pip install -r requirements.txt
python -m pip check
python -m pytest -v tests
```

实测环境（Apple M4 16 GB，macOS 15.6 arm64，Python 3.10.22，PyTorch 2.14.1，torchvision 0.29.2，CLIP `d05afc436d78f1c48dc0dbf8e5980a9d471f35f6`，pytest 9.2.0）下全部 **32 passed, 4 subtests passed**（零失败、零跳过），实测日志见 [evidence/pytest_v2.log](evidence/pytest_v2.log)。

### 5.2 离线复核随仓库归档的实验产物（无需下载数据或权重）

```bash
# 1. 复核 V1 历史归档（仅用 Python 标准库）
python verify_results.py

# 2. 复核 V2 第一阶段与第二阶段 4 组正式实验的逐图指标与权重不变量
python analyze_adaptive.py --run outputs/v2/flowers102_k4 --verify-only
python analyze_adaptive.py --run outputs/v2/pets_k1 --verify-only
python analyze_adaptive.py --run outputs/v2/pets_k4 --verify-only
python analyze_adaptive.py --run outputs/v2/pets_k8 --verify-only

# 3. 离线端到端烟测（微型随机 CLIP + 临时合成图，绝不联网或下载权重）
python run_adaptive.py --smoke --device cpu --out outputs/smoke
python analyze_adaptive.py --run outputs/smoke --bootstrap 200 --bootstrap-seed 42 --verify
```

### 5.3 从头复现正式实验

首次运行会自动通过 `torchvision` 下载官方 Oxford 数据集至 `data/`，并将 OpenAI CLIP ViT-B/16 权重缓存至 `~/.cache/clip/`（若已有本地数据目录，可通过 `--root /path/to/data --no-download` 指定）：

```bash
# 第一阶段：Oxford Flowers102（官方划分，K=4，3 种子）
python run_adaptive.py --dataset flowers102 --split official \
  --shots 4 --seeds 1 2 3 --epochs 30 --batch-size 32 \
  --n-views 8 --lam 8 --eps 0.1 --device auto \
  --methods zero coop fixed adaptive shuffled fusion \
  --out outputs/v2/flowers102_k4

python analyze_adaptive.py --run outputs/v2/flowers102_k4 \
  --bootstrap 10000 --bootstrap-seed 42 --verify

# 第二阶段：Oxford-IIIT Pet（官方划分，K ∈ {1, 4, 8}，3 种子）
for K in 1 4 8; do
  python run_adaptive.py --dataset pets --split official \
    --shots $K --seeds 1 2 3 --epochs 30 --batch-size 32 \
    --n-views 8 --lam 8 --eps 0.1 --device auto \
    --methods zero coop fixed adaptive shuffled fusion \
    --out outputs/v2/pets_k${K}
  python analyze_adaptive.py --run outputs/v2/pets_k${K} \
    --bootstrap 10000 --bootstrap-seed 42 --verify
done
```

> 注：Flowers102 官方每类训练集仅 10 张图，V2 严格模式下请求 `--shots 16` 会显式抛出 `ValueError`；运行中断后可原命令重跑，程序会校验 `config_fingerprint` 后自动分种子断点续跑。

### 5.4 单图推理与保留的 V1 旧版命令

```bash
# 使用 V2 提示检查点做单图新类推理（无需训练集或 class_weights.csv）
python predict.py \
  --ckpt outputs/v2/flowers102_k4/checkpoints/adaptive_seed1.pt \
  --images data/flowers-102/jpg/image_00612.jpg \
  --classes new --topk 3

# 保留兼容的 V1 入口
python analyze_pairs.py
python demo.py --dataset flowers102 --shots 4 --seed 1 --epochs 30 --lam 8 --n-views 8 --device auto
python run_experiment.py --dataset flowers102 --shots 4 --seeds 1 2 3 --lambdas 0 1 4 8 --epochs 30 --out outputs/k4
python aggregate.py --results outputs/k4/results --out outputs/k4/summary
```

---

## 6. 仓库结构与测试清单

```text
.
├── fsclip/                     # 核心算法与工程库
│   ├── reliability.py          # [V2] 原图级可靠性估计、均值归一化权重、独立随机置换
│   ├── model.py                # PromptCLIP 与支持可选类别权重的 consistency_loss / total_loss
│   ├── engine.py               # train_prompt（记录加权与未加权一致性损失）、predict_logits、线性探针
│   ├── data.py                 # 数据索引、显式 official/zhou 划分、V2 严格 K 与互斥防泄漏校验
│   ├── features.py             # SHA-256 单图确定性增强、V2 元数据校验缓存与冷/热命中统计
│   ├── pipeline.py             # 任务拼装（支持训练期 load_test=False 物理隔离测试集）
│   └── utils.py                # 原子写入、配置指纹、完整环境与权重 SHA-256 采集
├── run_adaptive.py             # [V2] 六方法配对实验主入口（支持断点续跑与离线 --smoke）
├── analyze_adaptive.py         # [V2] 逐图复算、防篡改审计、Bootstrap、LOCO、绘图与报告生成
├── predict.py                  # 兼容 V1/V2 检查点的独立推理脚本
├── demo.py / run_experiment.py / aggregate.py / verify_results.py / analyze_pairs.py / evaluate_saved.py
├── tests/                      # 11 个测试模块，共 32 项测试 + 4 个子测试（全离线运行）
├── outputs/v2/                 # 4 组完整可复核 V2 正式实验产物（flowers102_k4, pets_k1/4/8）
├── evidence/                   # V1 归档证据与 V2 pytest 实测日志（pytest_v2.log）
├── slides/ & tools/            # V1 阶段汇报材料与辅助工具
├── requirements.txt            # 按平台锁定的可复现依赖清单
└── README.md
```

**自动化测试覆盖矩阵（`tests/`）：**

| 测试模块 | 覆盖内容 |
|---|---|
| `tests/test_reliability.py` | 原图计数（4×8 视图只计 4 次）、复制视图不变性、均值判定 vs 多数票差异、并列取首类、手算 `[1/6, 1, 11/6]` 与全等边界、置换独立 RNG 隔离与多重集一致、缺失类/越界/无效 $\varepsilon$/NaN/零范数报错 |
| `tests/test_v2_model_engine.py` | 手算加权一致性 `14/9`（误差 < 1e−6）、全 1 权重与旧损失/梯度等价、$\lambda=0$ 回到纯 CE、非法权重拒绝、仅 `ctx` 获梯度（锚点与权重无梯度）、替换验证/测试集不改变权重与最终参数 |
| `tests/test_v2_data_features.py` | 显式 `split="official"` 不静默切 Zhou、Flowers 16-shot 显式报错、改变加载顺序与冷/热缓存不改变同图增强、V2 缓存元数据校验与旧缓存隔离 |
| `tests/test_v2_pipeline_audit.py` | 离线 `--smoke` 六方法端到端、断点续跑幂等性、保存重载逐位一致、独立 `predict.py` 新类推理、删方法/重复图/篡改 `metrics.json` 审计失败、正式模式缺数据拒绝降级合成 |
| 原有 7 个测试模块 | 保留 V1 全部 16 项回归测试（划分、汇总、守卫、模型、逐图配对复核、历史归档审计、旧管线集成） |

---

## 7. 局限性与审慎边界

1. **统计检验力有限**：每个配置使用 3 颗随机种子；Flowers102 上主指标 HM 的 95% 类别配对 Bootstrap 区间跨零（`adaptive - fixed` 为 `[−0.31, +1.15] pp`，`adaptive - shuffled` 为 `[−0.06, +1.83] pp`），需扩大种子数与多数据集检验后才能进一步判断跨任务的稳定增益。
2. **域与可靠性分布依赖**：Pets 独立验证清晰表明，当冻结 CLIP 在基础类上已高度可靠（几乎无 $r < 0.5$ 类别）时，自适应权重退化为近均匀权重，相对 `fixed`、`shuffled` 及简单 50/50 logits 融合 `fusion` 没有优势。
3. **共享提示的结构耦合**：所有类别仍共享同一组 4 × 512 上下文向量，调节某一类的文本锚点权重会通过共享参数间接影响其他类，因此不能声称每一类获得了彼此独立的优化。
4. **未在测试集上调参**：全部正式结果均基于预先固定的 $\lambda_0 = 8, \varepsilon = 0.1$ 与最后一轮模型，未执行针对测试集或新类的超参数搜索。

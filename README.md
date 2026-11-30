# 基于一致性约束的 CLIP 少样本图像分类

冻结 CLIP ViT-B/16，只学习 4 个文本上下文向量（CoOp 式提示学习，2,048 个参数），在交叉熵之外加入与冻结手工提示特征的余弦一致性损失：

```
L = CE(100 · cos(f, t_c), y) + λ · mean_c [1 − cos(t_c, t_c^clip)]      (λ = 0 即 CoOp)
```

评测采用 base-to-new 协议（CoCoOp）：只用基础类的 K 张/类图像训练，分别报告基础类、新类准确率及调和均值 HM。数据集为 Flowers102 与 Oxford-IIIT Pet，K ∈ {1, 4, 8}，种子 {1, 2, 3}，λ ∈ {0, 1, 4, 8}。

## 汇报材料

- 阶段汇报 PPT：[`slides/阶段汇报_CLIP少样本一致性约束.pptx`](slides/)（含演讲备注），PDF 版同目录。
- 第 9–10 页的 demo 结果表与预测图在本机运行 `bash scripts/demo.sh` 后，用 `tools/fill_ppt.py --demo outputs/demo/<时间戳>` 从 `results.json` 自动填入。

## 1. 环境（macOS Apple 芯片 / Linux + CUDA 均可）

```bash
conda create -n fsclip python=3.10 -y && conda activate fsclip
pip install torch torchvision                     # Mac 自动带 MPS；CUDA 机器按 pytorch.org 选择版本
pip install -r requirements.txt
pip install git+https://github.com/openai/CLIP.git
python scripts/env_check.py
```

- 国内 pip 慢可加 `-i https://pypi.tuna.tsinghua.edu.cn/simple`。
- CLIP 权重首次运行自动下载到 `~/.cache/clip/ViT-B-16.pt`；若下载失败，手动下载该文件后用 `--backbone /path/to/ViT-B-16.pt`。
- 设备自动选择 CUDA → MPS → CPU；MPS 出现算子报错时加 `--device cpu`。

## 2. 数据

首次运行会通过 torchvision 从牛津 VGG 官方页面自动下载到 `data/`（Flowers102 约 330 MB，Pets 约 800 MB）。

可选：若能获取 CoOp 的基准划分文件，放到下列位置即自动使用（与 CoOp/KgCoOp/CoPrompt 划分一致）：

```
data/flowers-102/split_zhou_OxfordFlowers.json
data/oxford-iiit-pet/split_zhou_OxfordPets.json
```

没有这两个文件时回退为牛津官方划分（Pets 的 trainval 按固定种子 0 分出 20% 验证集）。实际使用的划分记录在每份日志/结果的 `split_source` 字段。

## 3. 演示（汇报现场或录屏，< 10 分钟）

```bash
bash scripts/demo.sh                    # Flowers102, K=4, 种子 1, λ=8, 30 轮
```

依次输出：Git 提交记录 → 环境 → 零样本 CLIP → 训练 CoOp(λ=0) 与本方法(λ=8) → 结果表 → 对 8 张**新类**测试图像现场编码并预测 → `predict.py` 在全部 102 类标签空间中识别两张图片。产物在 `outputs/demo/<时间戳>/`：

| 文件 | 内容 |
|---|---|
| `demo.log` | 完整日志（时间、设备、torch 版本、commit 哈希、每轮 loss/准确率） |
| `results.json` | 配置、各方法 Base/New/HM、耗时、内存、逐图预测 |
| `predictions_new_classes.png` | 新类图像上零样本 vs. 本方法的预测（绿=正确） |
| `prompt_lam0.pt` / `prompt_lam8.pt` | 学到的上下文向量 |

用任意图片现场识别（例如手机拍的花）：

```bash
python predict.py --ckpt outputs/demo/<时间戳>/prompt_lam8.pt --images 我的花.jpg --classes all
```

把实测数字写回汇报 PPT（只读取 results.json，不手填数字）：

```bash
python tools/fill_ppt.py --pptx 阶段汇报_CLIP少样本一致性约束.pptx \
    --demo outputs/demo/<时间戳> --repo-url https://github.com/<你>/fsclip
```

首次运行要做最多约 8,000 次图像前向来建特征缓存（耗时取决于设备，请以日志实测为准），之后直接读 `cache/`。录屏若要压在 10 分钟内，可先运行一次建好缓存，录屏时再完整运行一遍（训练、评估、新类图像编码与预测都是现场计算）。

### 录屏建议（macOS）

`Cmd + Shift + 5` → 录制所选部分（终端窗口）→ 运行 `bash scripts/demo.sh` → 结束后打开 `predictions_new_classes.png` 展示 → 停止录制，导出为 `demo_recording.mp4`（QuickTime 默认 .mov，可用「文件 → 导出为」或 `ffmpeg -i in.mov -c:v libx264 -crf 23 demo_recording.mp4` 转换）。

## 4. 完整实验

```bash
bash scripts/run_grid.sh                      # 2 数据集 × K{1,4,8} × 种子{1,2,3} × λ{0,1,4,8}
DATASETS=flowers102 SHOTS=4 bash scripts/run_grid.sh   # 只跑一部分
python aggregate.py                           # → outputs/summary/summary.md, main_results.csv, 消融图
```

λ 的最终取值按**基础类验证集**平均准确率选择；新类不参与任何调参。

## 5. 可验证材料清单

1. 代码提交记录：`git log --oneline`；推送到 GitHub/Gitee 后提交仓库链接或具体 commit 链接。
2. 运行日志：`outputs/demo/*/demo.log`、`outputs/logs/*.log`（首行含 commit 哈希，可 checkout 复现）。
3. 结果文件：`outputs/demo/*/results.json`、`outputs/results/*.json`、`outputs/summary/`。
4. 运行截图 / 录屏：终端运行过程 + 预测图。

`.gitignore` 排除了数据、特征缓存和权重，但**保留**日志、结果与图片，便于随代码一起提交：

```bash
git add outputs && git commit -m "results: demo run on <设备>"
```

## 6. 代码结构

```
fsclip/data.py       数据索引、base/new 划分、K-shot 抽样（无 torch 依赖，有单元测试）
fsclip/features.py   CLIP 加载（fp32）、按图片缓存的图像特征（评估 1 视图 / 训练 8 个增强视图）
fsclip/model.py      TextEncoder、PromptLearner、余弦一致性损失
fsclip/engine.py     训练循环（CoOp 学习率策略）、评估、线性探针、计时与内存
fsclip/pipeline.py   任务构建 + 特征准备
run_experiment.py    单个 (数据集, K) 的完整实验
aggregate.py         汇总均值 ± 标准差、按验证集选 λ、消融图
demo.py / predict.py 演示与任意图片推理
tools/fill_ppt.py    把 demo 结果写入汇报 PPT
tests/               python tests/test_data.py && python tests/test_aggregate.py
```

## 7. 实现说明与已知限制

- 图像编码器冻结，因此训练只经过文本编码器；增强通过每张训练图预先缓存 8 个随机裁剪/翻转视图近似实现，与 CoOp 的在线增强略有差异。
- 训练采用最后一轮模型（与 CoOp 一致），不做早停。
- 一致性项与 KgCoOp 的约束等价（归一化特征下 ‖t − t^clip‖² = 2 − 2cos）；本项目关注的是极少样本下 λ 与 K 的关系、稳定性与成本。

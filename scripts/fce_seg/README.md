# YOLO11、FCE-YOLO11 与 YOLO26 实例分割：Linux 单卡训练与回收

在本 fork 的 `fce` 分支根目录执行。入口是 `scripts/fce_seg/train.py`。每个训练或评估阶段使用独立子进程；不用 SSH 密钥，不上传、不自动清理训练目录。以下路径仅为示例。

## 1. 准备一次

1. 使用独立 Python 3.12 环境，先安装与服务器驱动相容的 CUDA 版 PyTorch 和 torchvision。激活环境后执行 `uv pip install -e . openpyxl`。不要安装另一个 PyPI 版 Ultralytics。建议使用干净环境，不启用在线实验跟踪服务。
2. 将 `250126_dataset/origin` 的 `images/`、`labels_yolo_seg/`、`labels_labelme/` 原样上传，最后一项只用于按原始检测框短边分档。不要转换换行符或上传预览图。该入口针对这个版本的 133 张原图，逐文件核对汇总指纹。
3. 从可信来源准备官方未融合、80 类 COCO 的 `yolo11m-seg.pt`、`yolo11s-seg.pt`、`yolo26m-seg.pt`、`yolo26s-seg.pt` 到 `weights/`。`smoke/core` 只需 `yolo11m-seg.pt`。不能用检测权重、导出模型或上次训练的二分类权重替代；不要加载不可信 `.pt`。模型、数据和输出均放在仓库外。

```bash
nvidia-smi
df -h "$HOME"
python -c 'import torch, ultralytics; print(ultralytics.__file__, torch.__version__, torch.cuda.is_available())'
python scripts/fce_seg/train.py --help
```

## 2. 一次启动

先 `tmux new -s fce-seg`，在会话内激活上述环境、进入仓库根目录，再运行：

```bash
W="$HOME/fce-workspace"
python -u scripts/fce_seg/train.py --suite full \
  --data-root "$W/datasets/250126_dataset/origin" \
  --weights-dir "$W/weights" --output-root "$W/runs" \
  --device 0 --imgsz 1280 --batch 8 --workers 8
```

- `Ctrl+B` 后按 `D` 离开，`tmux attach -t fce-seg` 重新连接。tmux 只防 SSH 断开，服务器重启后需手动恢复。
- 首次在新机器上建议先将 `full` 改为 `smoke`，按正式分辨率和批量跑一轮 E06 和干净验证。独立 `smoke` 默认只汇总，不打包；要测试归档可显式加 `--pack analysis`。显存不足先减 `--batch`；若仍不足再统一改分辨率。正式批次会先跑独立 E06 预检，含 YOLO26 的批次还会预检 E10，各一轮，不计入结果。两项通过后才进入长队列。自动降 batch 会被拒绝。
- 只想检查环境、数据和计划时，在正式命令末尾加 `--prepare-only`，核查后用 `--resume-run` 启动同一批次。`--val-only` 则冻结为不运行最终测试的开发批次。正式批次默认为 200 轮，可用 `--epochs` 指定大于 20 的预算。
- 输出为 `runs/fce_seg_YYYYMMDD_HHMMSS/`。查看 `pipeline.log`、`status.json` 和 `experiments/<任务>/train.log`；预检日志在 `_work/smoke/experiments/`。磁盘估算不包括全部可视化、重试备份和其他用户的占用，需预留余量。

## 3. 恢复与回收

```bash
RUN="$HOME/fce-workspace/runs/fce_seg_YYYYMMDD_HHMMSS"  # 改为实际目录
# 中断、部分任务失败或仅完成准备后：
python -u scripts/fce_seg/train.py --resume-run "$RUN"
# 只打分析包，不训练、不评估；旧批次即使配置为 split 也只打分析包：
python -u scripts/fce_seg/train.py --pack-only "$RUN"
# 按需单独打图或权重（任选其一）：
python -u scripts/fce_seg/train.py --pack-only "$RUN" --pack visuals
python -u scripts/fce_seg/train.py --pack-only "$RUN" --pack weights
```

恢复须保留原路径、源数据、权重和同一版本代码，不能替换实验配置。已完成阶段跳过；训练中断时检查 `last.pt` 和阶段检查点、CSV 以及最佳权重是否一致。不具备续训条件时将原权重留在 `_work/`，仅从头重跑该任务。服务器 `weights/live*.pt` 保存与当前或阶段断点配套的 FP32 实时参数和 WIoU 运行均值，不进入回传包；恢复训练不能只复制一个 `last.pt`。正常收尾的 `last.pt` 已去除优化器。恢复不保证随机数流逐位一致。单任务失败不阻塞其他独立任务，批次会打包已有产物并以非零状态退出。预检失败、磁盘不足或外部中断时先排查，必要时单独执行 `--pack-only`。

正式训练默认只生成分析包，写到 `--output-root` 的**同级** `packages/`。保留服务器运行目录，后续可按需补包。`--pack-only` 复用已有汇总；缺失或早于最新任务状态时重新汇总（单打权重除外）。

| `--pack` | 文件后缀 | 内容 |
|---|---|---|
| `analysis`（默认） | `_analysis.tar.gz` | 汇总表、逐轮和逐图指标、日志、配置、划分与环境快照，不含图片和权重 |
| `visuals` | `_visuals.tar.gz` | 对比图、训练曲线、最终评估曲线与混淆矩阵、逐图表引用的预测和失败图，仅供内部使用 |
| `weights` | `_weights.tar.gz` | 每个任务已有的 `best_mask.pt`、`best.pt`、`last.pt` 和 `weights_index.json` |

`split` 一次生成三包；兼容 `results`（分析和图合包）和 `all`（三类合包）。不收录预检目录、训练和验证批次拼图、缓存、阶段和实时检查点。每包有 `MANIFEST.sha256` 和外部 `.sha256`，另有批次摘要。重名自动加 `_r02` 等版本号，按实际输出替换下方批次前缀。

```bash
# Linux 服务器，按实际批次替换通配前缀
cd "$HOME/fce-workspace/packages"
sha256sum -c fce_seg_YYYYMMDD_HHMMSS_analysis.tar.gz.sha256
```

```powershell
# Windows 本机，在仓库外的结果目录执行，替换账号、路径与批次号
scp 'user@server:/home/user/fce-workspace/packages/fce_seg_YYYYMMDD_HHMMSS_analysis*' .
Get-ChildItem fce_seg_YYYYMMDD_HHMMSS_analysis.tar.gz.sha256 | ForEach-Object {
    $expected, $name = (Get-Content $_.FullName -Raw).Trim() -split '  ', 2
    if ((Get-FileHash -Algorithm SHA256 $name).Hash -ne $expected) { throw "校验失败：$name" }
}
```

## 4. 划分与实验口径

- `prepare_dataset.py` 按编号、尺度和位置轨迹冻结候选组，非随机逐图划分。圆件 `i` 与 `i+35`、方板 `i` 与 `i+32` 同组（`square_0013` 缺号，0045 随所在轨迹）。**不是已确认的同步双目对**。为保留完整轨迹和测试集两类三档，训练/验证/测试为 **93/18/22**，没有硬凑 8:1:1。验证为圆件 24–28、方板 22–25 及其对应帧；测试为圆件 19–23、方板 16–21 及其对应帧。验证无小圆件，不能推断该分层表现。正式使用前建议核对 `reproducibility/split_manifest.csv`、`closest_pairs.csv` 和 `dataset_statistics.json`。缩略图灰度差只供筛查，不证明采集独立。
- `experiments.yaml` 定义公共参数和任务。`core` 跑 E01–06：YOLO11m 的 none/all，FCE m 的 none/lowlight/radiation/all。`standard` 增加 E07–08（YOLO11s 与 FCE s，均 all）、E09–10（YOLO26m，none/all）、E11（YOLO26s，all），共 11 个 seed 42 任务。`full` 全部配置各跑 42、123、2026，共 33 个任务。YOLO26 走原生双头训练，选模、独立验证与逐图预测均使用 `nms=False` 的一对一分支。`none` 只关自研像素退化；几何和 HSV 一致，不加 Albumentations 默认变换。训练时各来源图在 Mosaic 前独立抽档。
- 队列保留训练 AMP，每轮验证统一使用 FP32（官方与 FCE 相同，记入 `training.json` 的 `validation_precision`）。与早期跟随 AMP 验证的批次分开报告，选模轮次可能不同。WIoU 遇到非有限值不更新运行均值，异常批次损失仍如实记录。
- 固定 `FCE_FUSE_MODE=legacy`。官方用 CIoU，FCE 用 WIoU v3 框回归和原生 Segment 掩码损失；比较的是整体方案。FCE 按结构迁移同尺度权重，具体跳过项见 `weight_transfer.json`。`best.pt` 由原生综合 fitness 选择；主评估用验证集 Mask mAP50–95 严格提升时保存的 `best_mask.pt`。不选测试集最高分种子。保留 `last.pt`，不打包 `epoch*.pt`、缓存和训练数据副本。
- 所有训练和验证尝试结束后才统一评估测试集。标准 Box/Mask AP 只在干净集上计算。补充评估用 `conf=0.25`，同类预测中取外轮廓 IoU 最大者，IoU ≥ 0.5 才匹配，多余预测计误检；每张图一个目标。漏检时 IoU、Dice、原图 2 px Boundary F1 记零，另报仅匹配样本均值。只评外轮廓，不评方板中心孔。
- 鲁棒性：干净图 + 低照度、阴影、中/重噪声、细线、亮条、暗光叠加噪声。按图名与场景从 `20261228` 派生固定种子，参数见 `per_image.csv`。这些是同一原图的配对合成条件，不能视为独立采样或真实辐照实验。`speed.json` 记录指定设备 FP32、batch 1、预热 5 次和计时 20 次的结果。
- `summary.xlsx`、`summary.csv/json`、`comparison.csv` 和 `robustness.csv` 分开记录 val/test。只对已完成的同一实验分组求均值与样本标准差；`model_comparison.csv`、`augmentation_ablation.csv`、`scale_comparison.csv` 只比 seed 42。任务目录保留逐图、逐类、分尺度指标及示例图。配置、环境、代码与权重哈希见 `reproducibility/`。

# FCE 自研模块系统性审查报告

本报告记录 FCE-YOLO26 融合前对现有自研模块、损失函数、数据增强、评估与训练恢复流程的系统性审查结果，所有结论均基于本地可复现实验、历史分析包只读核查及文献定义对照。

## 1. 审查范围、基线与参考来源

### 1.1 环境与基线

- 代码基线：`fce` 分支 HEAD `ccdc2d62b`（相对历史批次 `fce_seg_20261229_225110` 所用 `e5f72d1f2` 仅变更 `scripts/fce_seg/{README.md,package.py,train.py}` 与 `tests/test_fce_package.py`，引入三级归档且不改变任何模型、损失、增强或评估算法）。
- 工作区保留：保留作者未提交的 `AGENTS.md` 修改，不回退或覆盖历史批次。
- 本地验证环境：Windows、Python `3.12.13`、PyTorch `2.15.0+cpu`（无 CUDA）、Ultralytics `8.4.230`（`.venv/Scripts/python.exe`）。
- 改动前基线测试（全部通过）：
  ```powershell
  .venv/Scripts/python.exe -B tests/test_fce_modules.py    # 10/10 PASS
  .venv/Scripts/python.exe -B tests/test_fce_augment.py    # PASS (0 failure)
  .venv/Scripts/python.exe -B tests/test_fce_seg_train.py  # 6/6 OK
  .venv/Scripts/python.exe -B tests/test_fce_package.py    # 6/6 OK
  .venv/Scripts/python.exe -B tests/test_fce_pretrained.py # 6/6 OK
  .venv/Scripts/python.exe -B tests/test_fce_evaluate.py   # 3/3 OK
  ```
- 历史分析包（只读核查，未读取权重二进制）：`data/result/fce_seg_20261229_225110_analysis.tar.gz`（604 个 tar 成员，含 `MANIFEST.sha256`）。
- 环境限制：本地无 CUDA、无官方 `yolo26s-seg.pt` / `yolo26m-seg.pt`（仅存在两份历史二分类 `best_mask.pt`）。CUDA AMP、RTX 5090 显存、吞吐与真实官方权重迁移须在服务器预检确认。

### 1.2 参考来源

- **BiFPN（Fast Normalized Fusion）**：Tan, Pang, Le, *EfficientDet: Scalable and Efficient Object Detection*, arXiv:1911.09070（Eq. 2：$O = \sum_i \frac{w_i}{\epsilon + \sum_j w_j} I_i$，ReLU 保证 $w_i \ge 0$，$\epsilon = 10^{-4}$）。
- **Coordinate Attention**：Hou, Zhou, Feng, *Coordinate Attention for Efficient Mobile Network Design*, arXiv:2103.02907。
- **Wise-IoU（WIoU v1 / v3）**：Tong et al., *Wise-IoU: Bounding Box Regression Loss with Dynamic Focusing Mechanism*, arXiv:2301.10051（Eq. 4–5）及作者公开仓库 `Instinct323/wiou` / `ZanjiaTong/Wise-IoU`。
- **官方 YOLO26-seg**：本仓库 `ultralytics/cfg/models/26/yolo26-seg.yaml`、`ultralytics/nn/modules/head.py`（`Segment26`）、`ultralytics/nn/modules/block.py`（`Proto26`）、`ultralytics/utils/loss.py`（`SegmentLoss26`、`E2ELoss`）。

---

## 2. 发现汇总表

状态分类：`已复现` / `有风险但未证实` / `检查未见异常` / `受环境限制未验证`。

| 编号 | 类别 | 模块 / 位置 | 状态 | 严重程度 | 影响旧实验 | 处理归类 |
|---|---|---|---|---|---|---|
| **C-01** | WIoU 恢复 | `scripts/fce_seg/worker.py:62,78-80` | 已复现 | **高（阻断 E13/E16）** | 否 | **阻断项（可直接处理）** |
| **A-01** | 通道解析 | `ultralytics/nn/tasks.py:2211-2216`（`BiFPN_Concat`） | 已复现 | 中（仅 `n/s` 受影响） | 是（改 `tasks.py` 破坏 E08 兼容） | **需作者确认** |
| **C-02** | WIoU 定义 | `ultralytics/utils/metrics.py:272-284`（`cw, ch` 未 detach） | 已复现 | 中（梯度方向偏差） | 是（改变 E03–E06/E08 口径） | **需作者确认** |
| **C-03** | WIoU 动态均值 | `ultralytics/utils/loss.py:199-200`（`momentum=0.9` 方向反常） | 已复现 | 中（均值几乎退化为单批） | 是（改变 E03–E06/E08 口径） | **需作者确认** |
| **C-04** | WIoU 数值 | `ultralytics/utils/metrics.py:276-284`（原生 FP16 溢出） | 已复现 | 低-中（仅原生 FP16；BF16 安全） | 否（FP32 不变） | 建议可选防护 / 预检确认 |
| **C-05** | WIoU 状态 | `ultralytics/utils/loss.py:172-200`（未判 `self.training`） | 已复现 | 低（当前 `ema` 独立，无串扰） | 否 | 保持现状（记录风险） |
| **C-06** | 历史异常 | `fce_seg_20261229_225110` 早期尖峰与 E06/42 第 6–7 轮全零 | 已复现（机制）/ 未证实（历史诱因） | 信息 | — | 无须修改代码 |
| **C-07** | 辅助语义损失 | `ultralytics/nn/modules/block.py:2045`（`Proto26`） | 检查未见异常 | 信息 | — | 无须修改（官方设计） |
| **B-01** | 注意力融合 | `ultralytics/nn/modules/fce_block.py:280-288`（`legacy` 衰减） | 已复现 | 低（有意设计） | 是（改模式影响权重与对比） | 保持 `legacy`；单列可选消融 |
| **B-02** | 注意力缓存 | `ultralytics/nn/modules/fce_block.py:292-299`（始终缓存） | 已复现 | 低（显存约 308/508 MiB） | 否（数值不变，但改测试契约） | 可选优化（按需缓存） |
| **B-03** | 参数边界 | `fce_block.py:140,183,198`（`dim_head=0`、`CoordCrossAtt`） | 已复现 | 低（正式 `s/m` 不触发） | 否 | 非阻断（边界防护可选） |
| **B-04** | 环境变量时机 | `fce_block.py:190-192`（导入时固化 `_FUSE_MODE`） | 已复现 | 低（`train.py` 已提前设置） | 否 | 保持现状（文档说明） |
| **A-02** | 融合命名与死分支 | `fce_block.py:16-67`（非 concat、ReLU 全负死亡） | 已复现 | 低（初始化为 1，正常收敛） | 否 | 保持现状 |
| **D-01** | 增强与评估 | `fce_augment.py`、`evaluate.py` | 检查未见异常 | — | — | 无须修改 |
| **D-02** | 非确定性警告 | `BiCoordCrossAtt` `AdaptiveAvgPool2d` CUDA 反向 | 已复现（历史日志） | 低（`warn_only=True`） | — | 如实记录 |
| **D-03** | FLOPs 统计与导出 | `thop` vs `FlopCounterMode`、自定义层 fuse | 已复现 | 信息 | — | 如实记录 |

---

## 3. 分项详查与证据

### A. BiFPN 特征融合与通道解析

涉及文件：`ultralytics/nn/modules/fce_block.py:16-67`、`ultralytics/nn/tasks.py:2211-2216`。

#### A-01：`BiFPN_Concat` 未显式指定 `c2` 时发生二次 `width` 缩放（`已复现` · `需作者确认`）

- **预期行为**：当 YAML 中 `BiFPN_Concat` 传空参数 `[]` 时，输入张量通道 `c1 = [ch[x] for x in f]` 已经历 `width` 缩放，输出通道应取 `max(c1)`。
- **实际实现**（`tasks.py:2213-2216`）：
  ```python
  c1 = [ch[x] for x in f] if isinstance(f, list) else [ch[f]]
  c2 = args[0] if args else max(c1)
  c2 = make_divisible(min(c2, max_channels) * width, 8)
  ```
  当 `args` 为空时，对已缩放的 `max(c1)` **再次乘以 `width`**。
- **实测证据**（`yolo11{n,s,m,l,x}-fce-seg.yaml`，前向 hook）：

  | 尺度（depth, width, max_ch） | 层号 / 来源 | 输入通道 `c1` | 对齐层 `realign_convs` | 实际输出通道 | 说明 |
  |---|---|---|---|---|---|
  | `s` (0.5, 0.5, 1024) | 14 `[-1, 8]` | `[512, 256]` | `Conv(512→256)`, `Identity` | `256` | `max=512 × 0.5 = 256` |
  | `s` (0.5, 0.5, 1024) | 17 `[-1, 5]` | `[256, 256]` | **`Conv(256→128)` × 2** | **`128`** | 原本同通道，因二次缩放产生两层 1×1 压缩 |
  | `s` (0.5, 0.5, 1024) | 20 `[-1, 8, 15]` | `[128, 256, 256]` | `Identity`, `Conv(256→128)` × 2 | **`128`** | `max=256 × 0.5 = 128` |
  | `s` (0.5, 0.5, 1024) | 23 `[-1, 12]` | `[256, 512]` | `Identity`, `Conv(512→256)` | **`256`** | `max=512 × 0.5 = 256` |
  | `m` (0.5, 1.0, 512) | 14 `[-1, 8]` | `[512, 512]` | `Identity` × 2 | `512` | `width=1.0`，无二次缩放 |
  | `m` (0.5, 1.0, 512) | 17 `[-1, 5]` | `[512, 512]` | `Identity` × 2 | `512` | `width=1.0`，无二次缩放 |
  | `m` (0.5, 1.0, 512) | 20 `[-1, 8, 15]` | `[256, 512, 512]` | `Conv(256→512)`, `Identity` × 2 | `512` | 唯一含对齐卷积的融合节点 |
  | `m` (0.5, 1.0, 512) | 23 `[-1, 12]` | `[512, 512]` | `Identity` × 2 | `512` | `width=1.0`，无二次缩放 |
  | `n` (0.5, 0.25, 1024) | 14/17/20/23 | `[256,128]` / `[128,128]` / `[64,128,128]` / `[128,256]` | 全部分支均建 `Conv` | `64/32/32/64` | 通道被压至 1/4 |
  | `l` (1.0, 1.0, 512) | 同 `m` | 同 `m` | 同 `m` | `512` | `width=1.0`，无影响 |
  | `x` (1.0, 1.5, 512) | 14/17/20/23 | `[768,768]` / `[768,768]` / `[384,768,768]` / `[768,768]` | 仅层 20 建 `Conv(384→768)` | `768` | `min(768,512)×1.5=768` 巧合抵消 |

  `m` 尺度特征图尺寸（`imgsz=1280`）：层 14 为 `80×80`，层 17 为 `160×160`，层 20 为 `80×80`，层 23 为 `40×40`；`s` 尺度空间尺寸相同。
- **影响范围**：`yolo26m-fce-seg`（E12/E13/E15）不受影响；**`yolo26s-fce-seg`（E14）直接受影响**。修改 `tasks.py` 会破坏历史 `E08`（`yolo11s-fce-seg`）与 `yolo11n-fce-seg` 权重兼容性。
- **备选方案**：
  1. **保留现状（推荐，跨代对齐）**：`tasks.py` 不变，`yolo26-fce-seg.yaml` 仍写 `BiFPN_Concat, []`，E14 与 E08 缩放语义完全一致，零破坏旧权重。
  2. 仅在 `yolo26-fce-seg.yaml` 显式传基准通道（如 `[512]`/`[512]`/`[512]`/`[1024]`）：`s` 尺度得 `256/256/256/512` 无二次缩放且不破坏 E08，但 E14 与 E08 内部 BiFPN 通道策略不一致（且 `s` 下 `256/256/256/512` 相比 `[128,128,256]` 略增参数和算力）。
  3. 修改 `tasks.py`：仅在 `args` 非空时乘 `width`（**破坏 E08 兼容性，不推荐**）。

#### A-02：命名、Fast Normalized Fusion 行为与边界（`已复现` · `保持现状`）

- `BiFPN_Concat` 实际执行「1×1 `Conv` 通道对齐 + Fast Normalized Fusion（$\text{ReLU}(w_i) / (\sum_j \text{ReLU}(w_j) + 10^{-4})$ 加权求和）」，输出通道数为 `output_ch` 而非 `sum(c1)`，与 EfficientDet arXiv:1911.09070 Eq. 2 一致；下游 `C3k2` 输入通道由 `ch[i]=c2` 正确承接，无拓扑失配。仅名称沿用 `Concat`（项目既有命名，不宜重命名以免破坏权重/YAML）。
- 边界测试证据（`audit_fce.py`）：
  - 2 路同通道 `[64,64]`、2 路异通道 `[64,128]`、3 路异通道 `[64,128,256]` 均前向正常且梯度有限；
  - 全负权重 `w=(-1,-1)` 或全零 `w=(0,0)`：`y_abs_max=0.0`，`x_grad=0.0`，`w_grad=0.0`（ReLU 死亡，分支长期无梯度）；混合权重 `w=(-0.5, 1.0)` 下负权重分支 `w_grad=0.0`；因初始化为全 `1.0` 且历史训练正常收敛，未见实际死亡证据；
  - FP16 下 `w=1e-6`、`w=0.0` 均有限（`float16(1e-4)=1.000166e-4`）；BF16 autocast 输出有限；
  - 额外 P4 连接（层 20 `[-1, 8, 15]`）正常参与计算与反向传播。

---

### B. 坐标交叉注意力

涉及文件：`ultralytics/nn/modules/fce_block.py:70-300`、`ultralytics/nn/tasks.py:2217-2289`。

#### 检查项与实测证据

- **非方形方向与缩放校验（`检查未见异常`）**：
  - `BiCoordCrossAtt(16, 16, reduction=2, num_heads=2)` 输入 `[1, 16, 5, 7]` 脉冲张量：
    - `attn_h`: `[1, 2, 5, 7]`，`softmax(dim=-1)` 每行之和 `1.0000..1.0000`（每个 H 位置聚合全 W 上下文）；
    - `attn_w`: `[1, 2, 7, 5]`，`softmax(dim=-1)` 每行之和 `1.0000..1.0000`（每个 W 位置聚合全 H 上下文）；
    - `gate_map`: `[5, 7]`，输出 `[1, 16, 5, 7]`。
  - 各尺度解析参数：`n` 为 `inp=128, heads=4, dim_head=4, mid_dim=16`；`s` 为 `inp=256, heads=4, dim_head=8, mid_dim=32`；`m/l` 为 `inp=512, heads=4, dim_head=16, mid_dim=64`；`x` 为 `inp=768, heads=4, dim_head=24, mid_dim=96`（全尺度均整除且 `s/m` 满足每头 ≥8 通道）。
  - 双向分支梯度实测（`256ch, 20×30`）：`legacy` 下 `h_grad=116.62, w_grad=115.30`；`additive` 下 `h_grad=244.00, w_grad=232.28`，双向均衡且有限。
  - `CoordAtt(64, 128, reduction=8)` 非方形 `[2, 64, 10, 14]` 正常输出 `[2, 128, 10, 14]`。

- **B-01：`legacy` 双门控初始化幅值衰减（`已复现` · `保持现状 + 可选后续消融`）**：
  - `legacy`（$\sigma(\text{out}_h)\cdot\sigma(\text{out}_w)$）：初始化时 `x_rms=1.0004`, `y_rms=0.2519`（幅值比 **0.2518**），`gate_mean=0.2510`, `x_grad_rms=0.2517`。
  - `additive`（$\sigma(\text{out}_h+\text{out}_w)$）：初始化时 `x_rms=0.9994`, `y_rms=0.5007`（幅值比 **0.5010**），`gate_mean=0.4993`, `x_grad_rms=0.5009`。
  - 极端负偏置（`-5.0`）：两种模式同样饱和（`gate_mean` 约 `4.5e-5` / `4.6e-5`，梯度约 `4.5e-5` / `4.6e-5`）。
  - **结论**：本轮严格保持 `FCE_FUSE_MODE=legacy`（符合需求与历史可比性）。`additive` 或残差门控 $x\cdot(1+\text{gate})$ 可作为后续独立消融验证项，收益为减少早期 ~75% 衰减，代价为不兼容旧权重且需重新训练对照。

- **B-02：`_last_*` 可视化缓存生命周期与显存开销（`已复现` · `可选优化`）**：
  - 每次 `forward()` 无条件写入 `_last_attn_h`、` _last_attn_w`、`_last_gate_map`、`_last_output`（已 `detach()`，不保留计算图，但**持续占用张量显存**；不在 `state_dict()` 内）。
  - `FCETrainer.save_model()` 已临时置 `None`，因此 `best.pt`/`last.pt`/`best_mask.pt` 不含缓存（`test_fce_pretrained.py:274` 实测确认）。但直接调用 `model.save()`/`torch.save()` 会连带序列化：`256×256, bs=1` 实测 pickle 体积由 `38.949 MiB` 增至 `40.245 MiB`（`+1.296 MiB`）。
  - `imgsz=1280, batch=8` FP32 每次前向估算缓存开销：
    - `s` 尺度：P3 `206.3 MiB` + P4 `101.6 MiB` = **`307.9 MiB`**；
    - `m` 尺度：P3 `406.3 MiB` + P4 `101.6 MiB` = **`507.9 MiB`**；
    （验证时 `ema.ema` 会再持有一份同类缓存；这与历史 RTX 5090 峰值 `E06 18.18 GiB vs E02 17.14 GiB`（`+1.04 GiB`）、`E08 9.54 GiB vs E07 8.81 GiB`（`+0.73 GiB`）量级相符。）
  - **建议**：若后续需要省显存，可新增默认 `save_vis=False` 开关并在可视化脚本按需打开（不改变数学结果和权重；需同步调整 `test_fce_modules.py:58-61`）。**本轮未改默认行为**，待作者确认是否需要。

- **B-03：参数边界缺陷（`已复现` · 非阻断）**：
  - `BiCoordCrossAtt(32, 32, reduction=8, num_heads=16)`：`dim_head = max(8, 4) // 16 = 0`，抛出 `ZeroDivisionError: 0.0 cannot be raised to a negative power`；`BiCoordCrossAtt(64, 64, 8, 3)` 静默将 `mid_dim` 截断为 `6`。
  - `CoordCrossAtt`（未接入正式模型）：`CoordCrossAtt(64, 128, 8, 4)` 在 `x * y_att` 处因无 `identity` 投影报错；`CoordCrossAtt(64, 64, 8, 3)` 在 `view` 处因非整除报错。
  - 正式 `yolo11/26` 的 `s/m` 均使用 `[512, 8, 4]`，`dim_head=8/16`，不触发。

- **B-04：`FCE_FUSE_MODE` 读取时机（`已复现` · 保持现状）**：
  - `fce_block.py:190` 在**模块导入时**固化类属性 `_FUSE_MODE`；导入后再修改 `os.environ["FCE_FUSE_MODE"]` 无效（实测仍为 `"legacy"`），且非法值静默回退 `"legacy"`。
  - `scripts/fce_seg/train.py:370` 在子进程导入 `ultralytics` 前已写入 `FCE_FUSE_MODE="legacy"`，正式队列及子进程一致无风险。

---

### C. WIoU v3 与训练稳定性

涉及文件：`ultralytics/utils/metrics.py:218-288`、`ultralytics/utils/loss.py:140-260, 485-486, 760-795, 1421-1454`、`scripts/fce_seg/worker.py:49-81`。

#### C-01：`_save_live` / `_restore_live` 不支持 YOLO26 `E2ELoss` 双分支 WIoU 状态（`已复现` · **阻断项，可直接处理**）

- **证据**：YOLO26 分割模型使用 `E2ELoss` 包裹两个独立的 `SegmentLoss26` 实例（`one2many`、`one2one`），实测一次前向后：
  - `criterion.one2many.bbox_loss is not criterion.one2one.bbox_loss` 为 `True`；
  - `o2m_mean = 0.596023`, `o2o_mean = 0.272172`（独立演化）；
  - 双头所有分支（`cv2/cv3/cv4`、`one2one_cv2/cv3/cv4`、`proto`）均收到有限且非零梯度。
- **问题 1**：`worker.py:62` 通过 `getattr(getattr(criterion, "bbox_loss", None), "_wiou_loss_mean", None)` 读取，在 `E2ELoss` 上恒得 `None`，导致 E13/E16 断点续训静默丢失双分支运行均值。
- **问题 2**：若 `_restore_live` 在 YOLO26 上无条件重新调用 `trainer.model.criterion = trainer.model.init_criterion()`，会覆盖 `BaseTrainer.resume_training()`（`trainer.py:1197-1201`）刚恢复好的 `updates`/`o2m`/`o2o` 调度权重！
- **修复方案（Phase 2 必做）**：在 `_save_live` / `_restore_live` 显式区分 `E2ELoss`（分别保存 `wiou_o2m`、`wiou_o2o` 及 `e2e_updates`）与单分支 `BboxLoss`（兼容旧 `wiou` 字段），复用已恢复的 `criterion` 实例并做一致性校验，缺失必要状态时拒绝续训。

#### C-02：`bbox_wiou` 未对最小外接框宽高 `cw, ch`（$W_g, H_g$）做 `detach`（`已复现` · `需作者确认`）

- **参考定义**：Wise-IoU arXiv:2301.10051 Eq. 4 中 $\mathcal{R}_{\text{WIoU}} = \exp\left(\frac{(x-x_{gt})^2+(y-y_{gt})^2}{(W_g^2+H_g^2)^*}\right)$，上标 `*` 表示将 $W_g, H_g$ 从计算图分离，防止模型为减小惩罚而**扩张**预测框而非靠近目标框。
- **符号与返回值**：`bbox_wiou` 返回度量 $1 - \mathcal{R}_{\text{WIoU}}(1-\text{IoU})$，`BboxLoss` 取 `1.0 - w_iou` 为损失，符号正确。
- **实测梯度偏差**：
  - 不相交框 `b1=[0,0,10,10]`、`b2=[100,100,110,110]`（目标在右下）：
    - 当前代码（未 detach）：`grad = [+0.007726, +0.007726, -0.009443, -0.009443]`（`x1, y1` 梯度为正，梯度下降将左上角向左上方推离目标以放大 $W_g, H_g$）；
    - 按原论文（detach `cw, ch`）：`grad = [-0.009443, -0.009443, -0.009443, -0.009443]`（四坐标一致朝目标移动）。
  - 重叠框 `b1=[10,10,30,30]`、`b2=[20,20,40,40]`：
    - 当前代码：`[-0.00634, -0.00634, -0.01901, -0.01901]`；
    - detach 版：`[-0.00988, -0.00988, -0.01901, -0.01901]`。
- **是否影响旧实验**：**是**，直接改变 E03–E06/E08 与历史 WIoU 行为的等价性。

#### C-03：`_wiouv3_focusing` 的 EMA `momentum=0.9` 方向反常（`已复现` · `需作者确认`）

- **参考定义**：原论文及官方实现使用 $\overline{\mathcal{L}_{\text{IoU}}} \leftarrow (1 - m)\overline{\mathcal{L}_{\text{IoU}}} + m \cdot \text{batch\_mean}$，其中 $m$ 取极小值（如 $m = 1 - 0.5^{1/7000} \approx 9.9\times10^{-5}$）以平滑追踪整体均值，初值通常为 `1.0`。
- **实际实现**（`loss.py:199-200`）：`momentum = 0.9` 且 `self._wiou_loss_mean = (1 - momentum) * running_mean + momentum * batch_mean`，即 **90% 权重给当前单一 mini-batch、仅 10% 给历史**；初值取首个有效 batch 均值。
- **实测证据**：prev=`0.5`, batch=`1.0` 时一步即跳至 `0.9500`。在 93 图、batch=8（12 batch/epoch）的小数据集上，离群度 $\beta$ 几乎退化为批内相对值。
- **聚焦曲线核查**（$\delta=3.0, \alpha=1.9$，公式与原论文 Eq. 5 一致，理论峰值 $\beta = 1/\ln 1.9 = 1.5580, r_{\max} = 1.3104$）：
  - `mean=1.0` 时：$\beta=0.0 \to 0.0000$, $0.5 \to 0.8293$, $1.0 \to 1.2033$, $1.5 \to 1.3095$, $2.0 \to 1.2667$, $3.0 \to 1.0000$, $4.0 \to 0.7018$；
  - 因有效 $L_{\text{WIoUv1}} \in [0, e] \approx [0, 2.718]$，`loss_iou.clamp(0, 4)` 不会截断正常样本，但在极小 `running_mean=0.15` 时，高损失样本 `2.0/3.0/5.0` 会迅速被压至 `0.0059/0.0001/0.0`。
- **是否影响旧实验**：**是**。若改为小动量，E13/E14 将与 E06/E08 的 WIoU v3 定义不一致。

#### C-04：边界数值与 AMP 风险（`已复现`）

- 相同框（`1.0`）、极小框（`0.196148`）、倒置框（`0.0`）、零宽高 `xywh`（`0.0`）、超大 FP32 坐标 `1e6`（`-1.718228`）在 FP32 下输出与梯度均有限；空前景返回 `(0.0, 0.0)` 且不初始化 `_wiou_loss_mean`；无效值不污染均值。
- **原生 FP16 溢出**：`[0,0,10,10]` vs `[100,100,110,110]` 得 `-inf`；stride-8 量级 `[0,0,10,10]` vs `[150,150,160,160]` 得 `-inf`（因 `(200^2+200^2) > 65504`）；`1e3` 得 `nan`。BF16 autocast 实测提升为 `torch.float32` 有限值（`-1.285183`）。PyTorch CUDA FP16 AMP 对 `pow/exp` 自动升 FP32，但 `b2_x1+b2_x2-b1_x1-b1_x2` 的 `pow(2)` 在某些路径下需在服务器确认（或后续可选在 `bbox_wiou` 对 fp16/bf16 显式转 `float32`，不影响 FP32 结果）。
- **`.item()` 同步开销**：CPU 上 1000 次 `_wiouv3_focusing` 共 `106.13 ms`（`0.1061 ms/call`）；GPU 端存在一次 host sync，在 12 batch/epoch 下影响极小，但需在服务器关注吞吐。

#### C-05：训练/验证状态隔离（`已复现` · 保持现状）

- `BboxLoss._wiouv3_focusing` 未判断 `self.training`，直接调用 `crit.eval()` 下 `_wiouv3_focusing` 仍会修改 `_wiou_loss_mean`（实测 `0.5 -> 0.9500`）。
- 但在 Ultralytics 训练流程中，验证器评估的是 `ema.ema`（深拷贝独立模块，且序列化时 `ema.criterion = None`），不会污染 `trainer.model.criterion`。仅在同一 `BboxLoss` 对象混跑 train/val 时存在风险。

#### C-06：历史分析包 `fce_seg_20261229_225110` 核查

- **早期验证损失尖峰**：以任一验证损失 `>100` 筛查，共 `25/33` 个任务在前 22 轮触发（共 `156` 条记录），第 23 轮起最大为 `12.67`。**并非 FCE 或 WIoU 独有**：
  - 官方 YOLO11m：`E01/42` 最高 `198,612`，`E02/2026` 最高 `667,897`；
  - 官方 YOLO26m：`E09/42` 最高 `836.756`；
  - FCE-YOLO11m：`E06/2026` 最高 `1,826,870`（`val/seg_loss` 第 5 轮）。
- **E06/42 第 6–7 轮验证损失与 AP 同时为零**：
  - 第 5 轮 `val/seg_loss=3344.44, val/dfl_loss=16.1896`，第 6–7 轮 `val/{box,seg,cls,dfl}_loss` 及全部 Box/Mask P/R/mAP 同为 `0`（同期训练损失正常：第 6 轮 `2.44976/1.51401/2.61722/2.80232`），第 8 轮恢复为 `val/seg_loss=6047.11`、第 10 轮出现非零 AP。
  - **机制复现**：在离线测试中将分类头偏置压至极端负值（`-100`, `weight=0`）使 `sigmoid` 下溢且 `align_metric` 全零，可精确产生 `fg_mask.sum()=0` 且全部 5 项损失与 AP 同为 `0.0`（若为 `NaN` 则 CSV 会记 `nan` 而非 `0`）。偏置 `-40` 时 `box/cls/dfl` 为 `0` 但 `seg_loss=5.19407`。
  - **归类**：全零机制「已复现」；因分析包不含第 6–7 轮 EMA 权重，当时触发极端负 logits 的直接来源（如早期 BN 统计量波动）标注为「受资料限制未直接证实」。
- **C-07：`val/sem_loss` 恒为 0（`检查未见异常`）**：实测 `Proto26.forward` 仅在 `self.training and return_semantic` 时返回 `(p, semantic)`；验证模式返回纯 `Tensor`，故 `pred_semantic` 为 `None`，属官方 YOLO26 设计。

---

### D. 增强、评估与工程开销

涉及文件：`ultralytics/data/fce_augment.py`、`ultralytics/data/dataset.py:354-360, 467-468`、`scripts/fce_seg/evaluate.py`。

- **增强与评估（`检查未见异常`）**：
  - `FCECorrupt` 挂载于 `YOLODataset.update_labels_info`（Mosaic 前逐原图独立抽档）；`none` 与验证集不挂载；`close_mosaic` 后钩子保留。
  - 分支总概率：`lowlight=0.4000`、`radiation=0.3000`、`all=0.7000`（30% 透传）；标签与原图均无原地修改；小目标（`<130 px` @ 720p）回退细线；`_bar`/`_object_gray` 在越界框或倒置框输入下安全不崩溃。
  - `evaluate.py` 固定基础种子 `20261228`，按 `blake2s(SEED:scenario:stem)` 派生并完整恢复 NumPy RNG 状态。

- **同尺度参数、计算量与 CPU 推理基准（`nc=2`，本地 FP32、bs=1、640×640，未融合）**：

  | 模型配置 | 参数量 | `get_flops(640)` | `get_flops(1280)` | CPU 推理（640, ms） |
  |---|---:|---:|---:|---:|
  | `yolo11s-seg.yaml` | 10,083,062 | 33.20 G | 134.26 G | 204.8 |
  | `yolo11s-fce-seg.yaml` | 10,102,911 | 33.49 G | 135.43 G | 230.5 |
  | `yolo11m-seg.yaml` | 22,360,758 | 113.63 G | 456.01 G | 494.9 |
  | `yolo11m-fce-seg.yaml` | 22,233,535 | 111.57 G | 447.74 G | 513.7 |
  | `yolo26s-seg.yaml` | 11,435,366 | 37.33 G | 152.25 G | 209.1 |
  | `yolo26m-seg.yaml` | 26,971,750 | 132.11 G | 531.39 G | 574.0 |

  （注：上述 CPU 延迟为本地 Intel Core Ultra 9 185H 估算基准，不可替代 RTX 5090 1280px 实测。）

- **算子统计覆盖（`BiCoordCrossAtt(512, 512)` @ `160×160`）**：
  - `thop`（`get_flops` 后端）：报告 **`74.875M MACs`**（其中 8 层 `Conv2d` `41.943M` + 2 层 `AdaptiveAvgPool2d` `26.378M` + 差额 `6.554M` 恰等于 4 次 `bmm` 矩阵乘 `4×4×160×160×16`；`sigmoid`、`weight_h*weight_w`、`identity*gate` 计 `0`）。
  - `torch.utils.flop_counter.FlopCounterMode`：报告 **`96.993M FLOPs`**（`convolution` `83.886M` + `bmm` `13.107M`，不含池化与逐元素运算）。
  - 两者均已涵盖核心注意力矩阵乘法；`thop` 额外计入池化窗口，口径上需注明。
- **融合、导出与确定性风险**：
  - `model.fuse()` 后 `BiFPN_Concat.realign_convs` 内的 `Conv` 正常融合，`BiCoordCrossAtt` 保持原类不融合。
  - 历史 `train.log` 证实：`BiCoordCrossAtt` 的 `AdaptiveAvgPool2d` 在 CUDA `deterministic=true` 下触发 `adaptive_avg_pool2d_backward_cuda does not have a deterministic implementation` 警告（仅 `E06` 出现，`E02`/`E10` 无此警告），`warn_only=True` 不中断训练但无法保证 GPU 逐位可复现。
  - `AdaptiveAvgPool2d((None, 1))` / `((1, None))` 在部分动态导出后端（ONNX/TensorRT）可能受限；本轮不新增部署后端。

---

## 4. 已确认决策与执行结果

经作者确认，本轮按以下最小改动且保持历史可比性的策略执行：

1. **A-01（`BiFPN_Concat` 二次 `width` 缩放）**：**保留现状**。`ultralytics/nn/tasks.py` 不修改，`yolo26-fce-seg.yaml` 仍使用 `BiFPN_Concat, []`，确保 E14（`yolo26s-fce-seg`）与历史 E08（`yolo11s-fce-seg`）缩放语义完全对齐且零破坏旧权重。
2. **C-02 & C-03（`bbox_wiou` 未 detach `cw/ch`、`momentum=0.9` 方向反常）**：**本轮保持现状**。E12–E16 沿用既有 WIoU v3 定义以确保与历史 E03–E06/E08 严格可比；修正版 `cw/ch` detach 与小动量留作后续独立分支消融。
3. **C-01（阻断项，已修复）**：扩展 `scripts/fce_seg/worker.py` 的 `_save_live`/`_restore_live`，分别保存和恢复 `E2ELoss` 双分支（`one2many`/`one2one`）的 `_wiou_loss_mean` 与 `e2e_updates`，保留 `resume_training()` 已恢复的损失调度权重，兼容旧 YOLO11 单分支与旧 YOLO26 CIoU 状态，缺失或损坏必要状态时拒绝续训且保留旧文件。
4. **C-04（工程防护，已修复）**：在 `ultralytics/utils/metrics.py` 的 `bbox_wiou` 入口对 `float16`/`bfloat16` 输入转 `float32` 计算（不改变 FP32 结果与历史权重），避免平方中心距离在低精度下溢出为 `-inf`/`nan`。
5. **B-02（`_last_*` 可视化缓存）**：本轮保持默认缓存行为不变，按需开关留作后续可选工程优化。

---

## 5. 复现脚本说明

上述数据由临时审查脚本（未入仓库）直接调用 `.venv/Scripts/python.exe -B` 产生，核心验证断言将在第二阶段合入 `tests/test_fce_modules.py` 及相关回归测试中。

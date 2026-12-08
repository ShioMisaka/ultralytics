# YAML 配置文件格式

YOLO 模型配置文件使用列表格式定义网络结构，路径位于 `ultralytics/cfg/models/<version>/`。

## 基本格式

```yaml
# [from, repeats, module, args]
- [-1, 1, Conv, [64, 3, 2]]  # 0-P1/2
```

| 字段 | 含义 |
|------|------|
| `from` | 输入层索引（`-1` 表示上一层，`[-1, 6]` 表示多分支融合） |
| `repeats` | 模块重复次数（经 `depth` 缩放） |
| `module` | 模块类名（须已导入到 `ultralytics/nn/tasks.py`） |
| `args` | 传递给 `parse_model()` 的模块参数列表 |

## 尺度（`scales`）与文件名解析规则（重要）

Ultralytics 的 `guess_model_scale()` 从**传入的 YAML 文件名**中解析尺度字母（`n`/`s`/`m`/`l`/`x`）：

- 传入 `yolo11m-fce.yaml` → 自动定位 `yolo11-fce.yaml` 并应用 `scales.m`；
- 直接传入裸文件名 `yolo11-fce.yaml` → 无尺度字母，默认退回到 `scales` 中第一项（即 `n` 尺度）并打印告警 `no model scale passed. Assuming scale='n'`。

因此多尺度实验或验证时，**务必传入带尺度后缀的名称**（如 `yolo11n-fce.yaml`、`yolo11m-fce.yaml`），不要只靠预训练权重名（如 `yolo11m.pt`）推断网络尺度。

## YOLO11 与 YOLO26 差异速查

- **YOLO11（`ultralytics/cfg/models/11/`）**：默认 `reg_max: 16`（DFL 分支）与传统 NMS 检测头，使用 `v8DetectionLoss`。
- **YOLO26（`ultralytics/cfg/models/26/`）**：YAML 顶部声明 `end2end: True` 与 `reg_max: 1`（DFL-free L1 分支），使用 `E2ELoss`（内部复用 `v8DetectionLoss`）。
- 两者均已支持 `iou_type`（`CIoU`/`DIoU`/`GIoU`/`WIoU`），自定义 Backbone/Neck 模块可直接插入 `26/` YAML 中使用，无需改写 `Detect` 头或损失函数。

## `args` 常见写法

```yaml
# 使用默认参数（输出通道=输入通道，自适应 reduction/num_heads）
- [-1, 1, BiCoordCrossAtt, []]

# 显式指定输出通道、reduction、num_heads（推荐，各尺度结构确定）
- [-1, 1, BiCoordCrossAtt, [512, 8, 4]]

# BiFPN_Concat 多分支融合
- [[-1, 8, 15], 1, BiFPN_Concat, []]
```

## Backbone 插入示例

```yaml
backbone:
  - [-1, 1, Conv, [64, 3, 2]]              # 0-P1/2
  - [-1, 1, Conv, [128, 3, 2]]             # 1-P2/4
  - [-1, 2, C3k2, [256, False, 0.25]]      # 2
  - [-1, 1, Conv, [256, 3, 2]]             # 3-P3/8
  - [-1, 2, C3k2, [512, False, 0.25]]      # 4
  - [-1, 1, BiCoordCrossAtt, [512, 8, 4]]  # 5 双向坐标交叉注意力
```

# AGENTS.md

本文件为 AI Coding Agent 在本仓库（`ShioMisaka/ultralytics`）中的操作指引。`CLAUDE.md` 指向本文件。

## 远程与分支规范（红线）

- `origin`：`https://github.com/ShioMisaka/ultralytics.git`
- `upstream`：`https://github.com/ultralytics/ultralytics.git`

1. **永远不要推送到上游仓库（`upstream`）**，所有 `git push` 只允许推送到 `origin`。
2. **`main` 分支与 `upstream/main` 保持完全一致，不做任何本地修改或自研提交**。
3. **`fce` 分支作为自研开发分支**，所有自研代码、配置、测试与文档变更均在 `fce` 分支进行。
4. **同步上游更新到 `fce` 必须使用 `rebase`，禁止使用 `merge`**：拉取上游并快进 `main` 后，在 `fce` 上执行 `git rebase main` 以保持自研提交线性叠加在 `main` 之上，验证测试通过后再以 `--force-with-lease` 推送到 `origin`：

```bash
git fetch upstream main
git checkout main && git merge --ff-only upstream/main && git push origin main
git checkout fce && git rebase main
python tests/test_fce_modules.py
git push --force-with-lease origin fce
```

## 自研改动清单（`fce` 分支）

除下表所列自研模块与最小必要注册点外，不无故重构上游核心代码，以降低后续拉取 `upstream/main` 变基时的冲突：

| 文件 | 变更性质 | 内容 |
|---|---|---|
| `ultralytics/nn/modules/fce_block.py` | 新增 | `BiFPN_Concat`、`CoordAtt`、`CoordCrossAtt`、`BiCoordCrossAtt`（含 `FCE_FUSE_MODE` 双模式兼容层与可视化钩子） |
| `ultralytics/nn/modules/__init__.py` | 扩展导出 | 导入并导出上述 4 个模块 |
| `ultralytics/nn/tasks.py` | 注册解析 | 顶部导入 + `parse_model()` 注册通道缩放与自适应参数解析 |
| `ultralytics/utils/metrics.py` | 新增函数 | `bbox_wiou()`（WIoU v1 距离注意力度量） |
| `ultralytics/utils/loss.py` | 扩展损失 | `BboxLoss` 支持 `iou_type`（`CIoU`/`DIoU`/`GIoU`/`WIoU`）与 `_wiouv3_focusing()`，`v8DetectionLoss` 透传 `iou_type` |
| `ultralytics/cfg/default.yaml` | 新增配置 | `iou_type: CIoU` |
| `ultralytics/cfg/models/11/yolo11-bifpn.yaml` | 新增配置 | YOLOv11 + BiFPN 模型配置 |
| `ultralytics/cfg/models/11/yolo11-fce.yaml` | 新增配置 | FCE-YOLOv11 模型配置（BiFPN + BiCoordCrossAtt） |
| `tests/test_fce_modules.py` | 新增测试 | FCE 四模块、YAML 多尺度构模、WIoU v3 聚焦曲线及 YOLO11/YOLO26 回归测试 |

- 新增自定义网络模块标准流程见 `.agents/skills/add-module/SKILL.md`。
- 提交信息规范见 `.agents/rules/git-commit.md`。

## 开发规范（遵循 Ultralytics 规范）

其余代码风格、架构边界与工程实践一律沿用 Ultralytics 规范：

- **改动最小化**：优先复用仓库已有能力，改动集中在最小必要范围；不引入不必要的兼容层、死代码或额外基础依赖。
- **格式与 lint**：以 `pyproject.toml` 中的 `[tool.ruff]` 为准（行宽 120）；使用 Google 风格 docstring 且参数带括号类型标注（`arg (int): ...`）；Python 源码保留 AGPL-3.0 头部注释。
- **接口约定**：精度配置使用 `quantize`，NMS 配置使用三态 `nms`（`None`/`True`/`False`），不再沿用已废弃的 `half`、`int8`、`end2end`；任务与模式排序遵循 `ultralytics/cfg/__init__.py` 中的 `TASKS` 与 `MODES`。
- **扩展边界**：通过子类化与 hook 扩展训练/预测流程，不复制整套引擎循环；保持延迟导入（避免顶层导入拉起 `torchvision` 等重依赖）。

### 常用命令

```bash
# 自研模块与 WIoU 回归测试
python tests/test_fce_modules.py
pytest tests/test_fce_modules.py -v

# 代码格式化与静态检查
ruff format . && ruff check --fix .

# 端到端推理冒烟测试
yolo predict model=yolo26n.pt
```

### 源码快速导航

以下路径相对 `ultralytics/`：

- 训练循环 / AMP / EMA / 断点续训 / DDP：`engine/trainer.py`、`utils/torch_utils.py`、`utils/dist.py`
- 损失函数与标签分配：`utils/loss.py`、`utils/tal.py`、`nn/tasks.py`（`init_criterion()`）
- 验证指标与评估：`engine/validator.py`、`models/yolo/<task>/val.py`、`utils/metrics.py`
- 推理、后处理与绘图：`engine/predictor.py`、`engine/results.py`、`utils/nms.py`、`utils/plotting.py`
- 全局配置项与校验：`cfg/default.yaml`、`cfg/__init__.py`（`CFG_*_KEYS`）
- 网络层注册与 YAML 解析：`nn/modules/`、`nn/modules/__init__.py`、`nn/tasks.py`（`parse_model()`）
- 模型导出与后端：`engine/exporter.py`、`utils/export/`、`nn/backends/`
- 数据集加载与增强：`data/utils.py`、`data/dataset.py`、`data/augment.py`

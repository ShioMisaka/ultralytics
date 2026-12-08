# FCE 自定义模块开发指引（`fce` 分支）

本分支基于 `upstream/main`（`ultralytics/ultralytics`）维护 FCE 系列自研网络模块与 WIoU v3 损失。
上游原版 `AGENTS.md` 与 `README.md` 保持未修改，以最小化后续与 `upstream/main` 同步时的合并冲突。

## 分支与远程约定

- `origin`: `https://github.com/ShioMisaka/ultralytics.git`
- `upstream`: `https://github.com/ultralytics/ultralytics.git`
- `main`: 保持与 `upstream/main` 零改动同步
- `fce`: 存放所有自研模块、配置与测试

同步上游更新：
```bash
git fetch upstream main
git checkout main && git merge --ff-only upstream/main && git push origin main
git checkout fce && git merge main   # 或 git rebase main
```

## 自研改动清单（最小侵入）

| 文件 | 变更性质 | 内容 |
|---|---|---|
| `ultralytics/nn/modules/fce_block.py` | 新增 | `BiFPN_Concat`、`CoordAtt`、`CoordCrossAtt`、`BiCoordCrossAtt`（含 `FCE_FUSE_MODE` 双模式兼容层与可视化钩子） |
| `ultralytics/nn/modules/__init__.py` | 扩展导出 | 导入并导出上述 4 个模块 |
| `ultralytics/nn/tasks.py` | 注册解析 | 顶部导入 + `parse_model()` 中注册通道缩放与自适应参数解析 |
| `ultralytics/utils/metrics.py` | 新增函数 | `bbox_wiou()`（WIoU v1 距离注意力度量） |
| `ultralytics/utils/loss.py` | 扩展损失 | `BboxLoss` 支持 `iou_type`（`CIoU`/`DIoU`/`GIoU`/`WIoU`）与 `_wiouv3_focusing()`，`v8DetectionLoss` 读取 `iou_type` 透传 |
| `ultralytics/cfg/default.yaml` | 新增配置 | `iou_type: CIoU` |
| `ultralytics/cfg/models/11/yolo11-bifpn.yaml` | 新增配置 | YOLOv11 + BiFPN 模型配置 |
| `ultralytics/cfg/models/11/yolo11-fce.yaml` | 新增配置 | FCE-YOLOv11 模型配置（BiFPN + BiCoordCrossAtt） |
| `tests/test_fce_modules.py` | 新增测试 | 模块前向/反向、YAML 多尺度构模、WIoU v3 聚焦曲线及 YOLO11/YOLO26 双分支回归测试 |

## 扩展新模块与回归验证

- 新增自定义模块步骤见 `.agents/skills/add-module/SKILL.md`
- 提交规范见 `.agents/rules/git-commit.md`
- 每次改动或同步 `upstream/main` 后运行回归测试：
  ```bash
  python tests/test_fce_modules.py
  ```

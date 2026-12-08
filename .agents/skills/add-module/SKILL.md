---
name: add-module
description: 向 ShioMisaka/ultralytics 的 fce 分支添加自定义神经网络模块。当用户请求添加新模块时使用此 skill：(1) 在 fce_block.py 实现注意力/卷积/融合模块，(2) 导出并注册到 tasks.py，(3) 编写 YOLO11/YOLO26 模型 YAML，(4) 补充测试、通过 ruff 检查并更新 AGENTS.md
---

# 添加新模块

向 `ShioMisaka/ultralytics` 的 **`fce` 分支**添加自定义神经网络模块（遵循 Ultralytics `v8.4+` 规范；**严禁在 `main` 分支提交或向 `upstream` 推送**）。

## 快速开始

核心文件位置：
- 模块实现：`ultralytics/nn/modules/fce_block.py`
- 模块导出：`ultralytics/nn/modules/__init__.py`
- 参数解析：`ultralytics/nn/tasks.py`（顶部导入 + `parse_model()`）
- 模型配置：`ultralytics/cfg/models/11/*.yaml` 或 `ultralytics/cfg/models/26/*.yaml`
- 单元测试：`tests/test_fce_modules.py`

## 工作流程

**按顺序执行以下步骤**，不要跳过或重组：

### 1. 创建模块实现

在 `ultralytics/nn/modules/fce_block.py` 中实现模块类（放在 `ultralytics.nn.modules.*` 下会自动被新版 `tasks.py` 的 `_SafeLoad` 白名单放行，兼容 `weights_only=True` 加载）：

```python
class YourModule(nn.Module):
    """Short one-line summary of the module."""

    def __init__(self, inp: int, oup: int, ...):
        """Initialize YourModule.

        Args:
            inp (int): Number of input channels.
            oup (int): Number of output channels.
        """
        super().__init__()
        # 模块实现

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply forward pass.

        Args:
            x (torch.Tensor): Input feature map of shape (N, C, H, W).

        Returns:
            (torch.Tensor): Output feature map.
        """
        return x
```

**代码规范（沿用 Ultralytics）**：
- 继承 `nn.Module`，带完整类型注解
- Google 风格 docstring 且参数类型写在括号内（`arg (type): ...`），匹配 `pyproject.toml` 的 `[tool.ruff]` 规则（行宽 120）
- 同步更新 `fce_block.py` 与 `ultralytics/nn/modules/__init__.py` 的导入和 `__all__`

### 2. 在 `tasks.py` 中导入并注册解析

1. 在 `ultralytics/nn/tasks.py` 顶部的 `from ultralytics.nn.modules import (...)` 中加入 `YourModule`。
2. 在 `parse_model()` 中选择**侵入最小**的注册方式（详见 [references/parse_patterns.md](references/parse_patterns.md)）：
   - 若构造签名为标准 `(c1, c2, ...)`（可选带 `n` 重复次数）：优先直接加入 `base_modules`（需要 `n` 时同步加入 `repeat_modules`），复用 Ultralytics 原生通道缩放逻辑；
   - 若为多输入 `list[int]`、允许省略输出通道（默认 `oup = inp`）或含自适应 `reduction`/`num_heads`：在 `elif m is Concat:` 后新增 `elif m is YourModule:` 分支。

### 3. 在模型 YAML 中使用

在 `ultralytics/cfg/models/11/`（YOLO11）或 `ultralytics/cfg/models/26/`（YOLO26，`end2end: True, reg_max: 1`）中引用模块：

```yaml
# [from, repeats, module, args]
- [-1, 1, YourModule, [256, 16]]
```

> **多尺度文件名注意**：Ultralytics 通过文件名中的尺度字母解析 `scale`（例如传入 `yolo11m-fce.yaml` 会加载 `yolo11-fce.yaml` 并启用 `m` 尺度；直接传裸文件名 `yolo11-fce.yaml` 会默认退回 `n` 尺度）。详见 [references/yaml_format.md](references/yaml_format.md)。

### 4. 验证测试与静态检查

1. 在 `tests/test_fce_modules.py` 中补充：
   - 模块独立前向形状与反向梯度有限性检查；
   - 至少 `n` 与 `m` 两个尺度的 `DetectionModel` 构模与前向验证（防止 width 缩放写错导致通道不匹配）。
2. 运行测试与代码格式检查：
   ```bash
   python tests/test_fce_modules.py
   ruff check ultralytics/nn/modules/fce_block.py ultralytics/nn/modules/__init__.py ultralytics/nn/tasks.py tests/test_fce_modules.py
   ```

### 5. 更新文档

- 更新根目录 `AGENTS.md` 中的“自研改动清单”表格（**不修改上游 `README.md`**）。
- 如新增通用模块且有复用价值，同步更新 [references/existing_modules.md](references/existing_modules.md) 概览表。

## 参考资源

- **参数解析模式**：[references/parse_patterns.md](references/parse_patterns.md)
- **现有模块概览与模板**：[references/existing_modules.md](references/existing_modules.md)
- **YAML 配置与 YOLO11/YOLO26 规范**：[references/yaml_format.md](references/yaml_format.md)

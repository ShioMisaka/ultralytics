# 当前模块概览与模板

`ultralytics/nn/modules/fce_block.py` 中已注册的自定义模块（均通过 `ultralytics/nn/modules/__init__.py` 导出，并自动兼容 `v8.4+` `_SafeLoad`）：

| 模块 | 构造参数 | 核心作用 |
|------|---------|----------|
| `BiFPN_Concat` | `(c1: list[int], c2: int \| None = None)` | 1×1 通道对齐 + ReLU 归一化可学习加权特征融合 |
| `CoordAtt` | `(inp: int, oup: int, reduction: int = 32)` | 标准坐标注意力（H/W 方向空间依赖，arXiv:2103.02907） |
| `CoordCrossAtt` | `(inp: int, oup: int, reduction: int = 32, num_heads: int = 1)` | 单向 H↔W 坐标交叉注意力 |
| `BiCoordCrossAtt` | `(inp: int, oup: int, reduction: int = 32, num_heads: int = 4)` | 对称双向坐标交叉注意力；支持 `FCE_FUSE_MODE`（`legacy` / `additive`）及可视化钩子（`_last_attn_h`/`_last_attn_w`/`_last_gate_map`/`_last_output`） |

完整源码请直接阅读 `ultralytics/nn/modules/fce_block.py`。

## 新模块模板（Ultralytics Google Docstring 风格）

```python
class YourModule(nn.Module):
    """Short one-line description of YourModule."""

    def __init__(self, inp: int, oup: int, param1: int = 16, param2: int = 4):
        """Initialize YourModule.

        Args:
            inp (int): Number of input channels.
            oup (int): Number of output channels.
            param1 (int): Description of param1.
            param2 (int): Description of param2.
        """
        super().__init__()
        # 模块实现

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Perform forward pass.

        Args:
            x (torch.Tensor): Input tensor of shape (N, C, H, W).

        Returns:
            (torch.Tensor): Output tensor of shape (N, oup, H, W).
        """
        return x
```

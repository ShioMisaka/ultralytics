# 当前模块代码参考

`ultralytics/nn/modules/fce_block.py` 中已注册的自定义模块概览：

| 模块 | 构造参数 | 核心作用 |
|------|---------|----------|
| `BiFPN_Concat` | `(c1: list[int], c2: int \| None = None)` | 1×1 通道对齐 + ReLU 归一化可学习加权特征融合 |
| `CoordAtt` | `(inp: int, oup: int, reduction: int = 32)` | 标准坐标注意力（H/W 方向空间依赖，arXiv:2103.02907） |
| `CoordCrossAtt` | `(inp: int, oup: int, reduction: int = 32, num_heads: int = 1)` | 单向 H↔W 坐标交叉注意力 |
| `BiCoordCrossAtt` | `(inp: int, oup: int, reduction: int = 32, num_heads: int = 4)` | 对称双向坐标交叉注意力；支持 `FCE_FUSE_MODE`（`legacy` / `additive`）及可视化钩子（`_last_attn_h`/`_last_attn_w`/`_last_gate_map`/`_last_output`） |

完整源码请直接阅读 `ultralytics/nn/modules/fce_block.py`。

## 新模块模板

```python
class YourModule(nn.Module):
    """模块描述

    Args:
        inp: 输入通道数
        oup: 输出通道数
        param1: 参数1说明
        param2: 参数2说明
    """

    def __init__(self, inp: int, oup: int, param1: int = default1, param2: int = default2):
        super().__init__()
        # 模块实现

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 前向传播
        return x
```

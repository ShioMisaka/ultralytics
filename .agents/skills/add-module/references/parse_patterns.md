# 参数解析模式

在 `ultralytics/nn/tasks.py` 的 `parse_model()` 方法中配置模块注册与参数解析。

## 核心变量

| 变量 | 含义 |
|------|------|
| `f` | 输入层索引（`-1` 为上一层，`list[int]` 为多分支输入） |
| `ch` | 各层输出通道数列表 |
| `ch[f]` | 上一层输出通道数（已应用 `width` 缩放） |
| `args` | YAML 中配置的参数列表 |
| `c2` | 当前层输出通道数（写入 `ch` 供后续层使用） |
| `width` | 全局宽度缩放系数（由模型 `scale` 决定） |
| `max_channels` | 最大通道数上限 |
| `make_divisible()` | 将通道数对齐到 8 的倍数 |

## 解析模式

### 模式 0: 优先复用 Ultralytics 原生 `base_modules` / `repeat_modules`

若新模块满足标准签名 `(c1, c2, *extra_args)`（且 YAML 必填输出通道 `args[0]`），直接将其加入 `parse_model()` 顶部的 `base_modules` 即可自动完成 `c1 = ch[f]` 与 `c2 = make_divisible(min(args[0], max_channels) * width, 8)`；若还接受重复次数参数 `n`（签名 `(c1, c2, n, *extra_args)`），再加入 `repeat_modules`。无需编写额外 `elif` 分支，对上游代码侵入最小。

### 模式 1: 单输入，输出通道可选（`elif m is Concat:` 后）

适用于允许省略 `oup`（默认等于输入通道 `inp`）或含自适应参数的注意力/增强模块：

```python
elif m is YourModule:
    inp = ch[f]
    oup = args[0] if args else inp
    if args:  # 仅当 YAML 显式指定输出通道时应用 width 缩放，避免对 ch[f] 二次缩放
        oup = make_divisible(min(oup, max_channels) * width, 8)
    param = args[1] if len(args) > 1 else default
    c2 = oup
    args = [inp, oup, param]
```

**示例**：`CoordAtt`、`CoordCrossAtt`、`BiCoordCrossAtt`

### 模式 2: 多输入特征融合（`list[int]` 通道）

适用于融合多个输入特征层的模块：

```python
elif m is YourFusionModule:
    c1 = [ch[x] for x in f] if isinstance(f, list) else [ch[f]]
    if args:
        c2 = make_divisible(min(args[0], max_channels) * width, 8)
    else:
        c2 = max(c1)  # ch[x] 已经过 width 缩放，默认不再二次乘 width
    args = [c1, c2]
```

> **历史兼容说明**：现有 `BiFPN_Concat` 的解析分支保留了早期 `c2 = make_divisible(min(c2, max_channels) * width, 8)` 逻辑（即使 `args` 为空也会再乘一次 `width`），以兼容已有论文架构与权重，**请勿随意改动 `BiFPN_Concat` 既有分支**；但新增多输入融合模块建议采用上方不二次缩放的写法。

### 模式 3: 固定输出通道（不随 `width` 缩放）

适用于输出通道必须固定的特殊层：

```python
elif m is YourFixedOutputModule:
    inp = ch[f]
    c2 = args[0]
    args = [inp, c2]
```

### 模式 4: 多可选参数（含自适应 `reduction` / `num_heads`）

参考 `tasks.py` 中 `BiCoordCrossAtt` 的实现：当 YAML 未指定 `reduction` 或 `num_heads` 时，按 `inp` 动态计算并确保每个注意力头至少 8 个通道，防止在 `n` 尺度下出现 `dim_head == 0` 导致除零或 reshape 失败。

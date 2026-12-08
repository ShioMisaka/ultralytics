# Git 分支、推送与提交规范

## 分支与推送红线

1. **禁止推送到上游仓库（`upstream`）**：所有 `git push` 只允许推送到 `origin`（`https://github.com/ShioMisaka/ultralytics.git`）。
2. **`main` 分支保持纯净**：`main` 严格与 `upstream/main` 一致，禁止在 `main` 上直接提交自研代码，仅用于 `--ff-only` 同步上游更新。
3. **开发均在 `fce` 分支进行**：所有自研模块、配置、测试与文档变更都在 `fce` 分支（或从 `fce` 切出的特性分支）上提交并推送到 `origin`。
4. **同步 `main` 到 `fce` 必须使用 `rebase`，禁止使用 `merge`**：从 `upstream/main` 快进更新 `main` 后，在 `fce` 分支执行 `git rebase main` 保持线性提交历史，禁止用 `git merge main` 产生合并提交；验证测试通过后再使用 `git push --force-with-lease origin fce` 推送到 `origin`。

## 提交信息格式（Conventional Commits）

所有提交使用中文，格式为 `<type>(<scope>): <简明描述>`（`<scope>` 可选）：

| 类型 | 说明 |
|------|------|
| `feat` | 新功能 / 新模块 |
| `fix` | 修复 bug |
| `docs` | 文档变更 |
| `refactor` | 代码重构（无功能变化） |
| `test` | 添加或更新测试 |
| `chore` | 维护任务、依赖、配置 |

### 规则

1. **标题行**：不超过 50 字符，末尾不加句号
2. **正文**：多文件或跨模块变更时用无序列表列出要点
3. **无 AI 标识**：不包含 "生成于 AI"、"Co-Authored-By" 等 AI 署名信息

### 示例

```bash
feat(fce): 新增 BiCoordCrossAtt 双向坐标交叉注意力模块
fix(loss): 修复 WIoU v3 聚焦系数在难样本上的衰减偏差
test(fce): 补充 YOLO26 端到端损失的 WIoU 回归测试
docs: 更新 AGENTS.md 远程与分支开发规范
```

# 著作权侵权风险智能评估系统 — 项目摘要

## 当前代码库

主仓库来源：已从 `anime-compliance` 迁入本 workspace（2026-07-06）。

训练数据（11 角色，junction 挂载）：

```
data/characters/   # → model_training/characters（约 9GB，5577 条）
```

## 阶段进度（过半）

| 阶段 | 状态 | 说明 |
|------|------|------|
| 阶段1 数据与特征工具 | ✅ 基本完成 | manifest、索引、部位特征、几何指标 |
| 阶段2 模型验证 | 🔄 进行中 | 回归 eval、阈值校准、律所试点待做 |
| 阶段3 系统集成 | ⏳ 待开始 | Web SaaS、批量 API、商业套餐 |

## 核心创新点（已实现 / 规划中）

- ✅ 多模态视觉特征：部位 CLIP + 几何（泪痣 5px、发梢弧度等）
- ✅ 思想/表达过滤：generic_filter、部位权重矩阵
- 🔄 司法判例数据库：当前以 `judicial_defaults` + eval 用例代替，后续扩展 `data/cases/`
- ⏳ 文字/音乐模态、区块链存证

## 里程碑

- **M1** 技术可行性 + 案例库雏形 → 当前 eval/test_labels.csv + forensic references
- **M2** 核心模型内测 → 回归 baseline `artifacts/eval/baseline_H_finetuned.json`
- **M3** 正式发布 → API + 白皮书 + 专利/著作权申请

## AI 团队使用

- Rules：`.cursor/rules/` — 常设规范
- Agents：`.cursor/agents/` — 专家角色（CV、法律、ML 等）
- Skills：`.cursor/skills/` — 可复用工作流，用 `/skill-name` 调用

详见 `docs/MIGRATION.md`。

# AI Team Quick Reference

## Slash Commands（在 Agent 输入框输入）

| 命令 | 用途 |
|------|------|
| `/visual-feature-extract` | 单张特征提取 |
| `/similarity-scoring` | 角色相似度比对 |
| `/case-matching` | 用例/阈值对齐 |
| `/report-generator` | 生成风险报告 |
| `/threshold-calibration` | 阈值校准 |
| `/legal-review` | 法律措辞审查 |
| `/data-annotation` | 测试标注 |
| `/model-eval-ab-test` | 回归/A/B |
| `/case-db-sync` | 数据同步 |
| `/batch-assessment` | 批量评估 |
| `/feature-dictionary` | 特征词典 |
| `/infringement-whitepaper` | 白皮书 |

## 专家 Agent

`cv-engineer` · `legal-analyst` · `ml-researcher` · `backend-architect` · `frontend-dev` · `data-curator` · `qa-validator` · `tech-writer`

示例：「用 cv-engineer 分析 test_img 里 hakurei_reimu 的特征提取问题」

## 端到端

```
/visual-feature-extract → /similarity-scoring → /report-generator → /legal-review
```

## 迁入代码

✅ 已完成 — 见 `docs/MIGRATION.md`

## 常用指令

见 **`docs/USAGE.md`**（推理、回归、AI 团队用法）

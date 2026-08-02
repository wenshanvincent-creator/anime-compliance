# 团队任务分配（导师方案 · 2026-07-07）

## 策略摘要

| 决策 | 来源 |
|------|------|
| Near-OOD：12 类微调（11 库内 + `_ood`） | 导师 |
| Late fusion，high 需部位+几何双确认 | 导师 |
| Selective classification，低置信度主动放弃 | 导师 |
| 几何低置信度 **不** abstain，仍输出数值 | 导师 |
| Operating point：**precision 高、recall 低** | 导师 |
| Composite：**暂时关闭** | 导师 + 案例调研 |

## 已落地（代码/配置）

- `config.yaml`：ood_training、selective_classification、late_fusion、composite off、阈值收紧
- `src/dataset.py`：`_ood` 单类采样
- `src/selective_classification.py`、`src/ood_classifier.py`
- `src/forensic_features.py`：late fusion high_requires_both
- `src/retriever.py`：OOD 分类器 + selective reject
- `scripts/01_build_manifest.py`：合并 OOD 训练样本
- `scripts/02/08`：索引排除 `_ood` 类

---

## 任务看板

### ml-researcher（主责：Near-OOD 微调）

| # | 任务 | 命令 | 验收 |
|---|------|------|------|
| M1 | 从 `anime-compliance` **恢复**旧 `artifacts/finetuned/`（CPU 微调已降级） | 复制目录 | 回归 Top1 ≥ 80% |
| M2 | 重建 manifest（含 ~400 张 `_ood`） | `python scripts/01_build_manifest.py` | manifest 含 `_ood` 行 |
| M3 | **GPU** 12 类微调 4 epoch | `python scripts/07_finetune_clip.py --epochs 4` | val_top1 含 _ood 可分 |
| M4 | 重建 finetuned 索引（仅 11 库内） | `08` + `10` | index labels 仍 11 |
| M5 | 回归 + baseline 对比 | `05_eval_regression.py --compare baseline` | negative 100%，IN_LIBRARY_FP < 15 |
| M6 | 扫 `ood_training.reject_threshold`（0.35–0.55） | 小脚本或手动 | near-OOD negative(1) 过 |

### cv-engineer（主责：Late fusion + 特征路径）

| # | 任务 | 说明 |
|---|------|------|
| C1 | 验证 late fusion 降级逻辑（仅部位 high → medium） | 跑 `13_forensic_smoke_test` |
| C2 | 确认几何指标 heuristic 下仍输出（不 abstain） | 检查 JSON forensic_metrics |
| C3 | 评估 WD14 替换 CLIP 属性（问题 7，可选） | 原型 PR |

### qa-validator（主责：Operating point）

| # | 任务 | 说明 |
|---|------|------|
| Q1 | 按 case_type 统计 precision/recall | single / negative / other_ip |
| Q2 | 统计 `selective_reject` 比例 | 目标：误报下降，可接受漏报 |
| Q3 | **不再考核** composite FN（已关闭） | 从 test_labels 标注 composite 用例 enabled=0 |
| Q4 | negative(1) 昔涟类 near-OOD 专项用例 | 微调后必须通过 |

### legal-analyst（主责：案例与措辞）

| # | 任务 | 说明 |
|---|------|------|
| L1 | 更新 `docs/legal/cases-summary.md`：composite 暂弃理由 | 多特征融合起诉案例少 |
| L2 | 审查 selective_reject 文案 | 「建议人工复核」 |
| L3 | 规划 `data/cases/` 前 10 条（非阻塞） | 接 case-matching skill |

### backend-architect（主责：推理链整合）

| # | 任务 | 说明 |
|---|------|------|
| B1 | `DetectionResult` 增加 `selective_status`、`ood_classifier` 字段 | API 向后兼容 |
| B2 | 确认 composite disabled 时 JSON 字段稳定 | `/detect` 契约测试 |

### frontend-dev（可并行）

| # | 任务 | 说明 |
|---|------|------|
| F1 | 上传页 + 结果展示 | 显示 selective_reject / out_of_scope |
| F2 | 页脚 disclaimer | legal-analyst 审定文案 |
| F3 | **S1 画师报告**（已完成） | `artist_report`、三栏 UI、`POST /report` |
| F4 | **特征优先模式**（已完成） | `feature_first.enabled`；OOD 不拦截特征；评测 `feature_fp_control` |

### 特征优先（当前默认）

- `config.yaml` → `feature_first.enabled: true`
- 风险与修改建议以 `forensic_features` / `exceeded_features` 为准
- OOD / 视觉 Top1 仅作归属参考与锚点，写入 `screening_mode: feature_first`
- 关闭：设 `feature_first.enabled: false` 恢复旧「角色优先 + OOD 拦截」行为
- **P1**：阈值 A/B 回摆、`/warmup` 预热、IN_LIBRARY_FP 降为咨询 KPI
- **P0**：软提示 `soft_tips`、上传模式原创/同人、`docs/DEMO.md` + 页内「演示说明」
- **P2 延期**：见 `docs/FUTURE-WORK.md`

### S2 规划

见 **`docs/S2-PLAN.md`**（弱角色微调、gen-art 区域索引、分割门控、画师评测集）。

### data-curator

| # | 任务 | 说明 |
|---|------|------|
| D1 | 维护 `data/characters/_ood` junction | ~400 图，多 IP 子目录 |
| D2 | `test_labels.csv`：composite 用例 `enabled=FALSE` | 与 Q3 对齐 |
| D3 | 新增 near-OOD 标注：`negative (1)` needs_review 说明 | 导师验证用 |

### tech-writer

| # | 任务 | 说明 |
|---|------|------|
| T1 | 更新 ROADMAP / 白皮书：late fusion + selective 章节 | 引用导师决策 |
| T2 | API 文档补充新 compliance_status 枚举 | in_scope / out_of_scope / selective_reject |

---

## 执行顺序（本周）

```
D1 → M2 → M1(恢复旧索引) → [GPU] M3→M4 → M5→M6
并行：C1, Q2, F1, L1
```

## 在本对话指挥示例

```
ml-researcher：恢复 finetuned 索引，重建 manifest，准备 12 类微调命令
qa-validator：把 composite 用例 disabled，跑回归看 selective_reject 比例
legal-analyst：写 composite 暂停的法理说明一段
frontend-dev：detect 结果页展示 selective_reject 状态
```

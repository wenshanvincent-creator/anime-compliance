# S2 实施计划 · 模型与数据强化

> 前置：**S1 已完成**（`artist_report` API、部位证据可视化、中文行动卡片、参考图并排、Markdown 导出）。  
> 本文档仅规划 S2，**不在 S2 启动前改动当前生产配置**（`ood_binary` 0.71 + `ood_gallery` margin 0.05 / sim 0.90 + 11 类 `H_finetuned`）。

---

## 目标

在保持 **precision-first** 与现有三层 OOD 的前提下，提升：

1. **弱角色**（alice / youmu / remilia）库内 Top1 与部位可解释性  
2. **AI 生成图**上的部位索引稳定性  
3. **分割质量**可观测，避免 rembg 失败时误导画师  
4. **画师场景**可回归的专用评测集  

---

## 范围外（S2 不做）

| 项 | 理由 |
|----|------|
| 12 类联合 CPU 微调替换主 CLIP | 已验证 Top1 69%、FP 29，劣于当前 80% |
| 单独下调 `ood_binary` 阈值 | 需完整 sweep + 回归，非 S2 默认项 |
| 关闭 gallery OOD | 用户已接受 combined 配置 |
| Composite 复合触发重开 | 产品策略 precision-first，维持关闭 |

---

## 工作包

### S2-A · 弱角色 GPU 微调（ml-researcher + data-curator）

**问题**：alice、youmu、remilia 在 58 例回归中易与近邻角色混淆；全局 CLIP 对细粒度配饰区分不足。

| 步骤 | 动作 | 产出 |
|------|------|------|
| A1 | 从 `eval/test_labels.csv` + `hard_pairs` 导出弱角色子集 manifest | `data/manifest_weak_roles.csv` |
| A2 | **GPU** 运行 `07_finetune_clip.py`：仅 hard_pairs 或 class-weighted loss | `artifacts/finetuned_weak/` |
| A3 | `08` + `10` 重建索引（**仍 11 库内类**，不含 `_ood` 入 index） | 新 `gallery_meta` |
| A4 | `05_eval_regression.py --compare` 对比 baseline `20260707_123548_H_finetuned` | JSON 报告 |
| A5 | 若 Top1 ≥ 80% 且 IN_LIBRARY_FP ≤ 15 → 候选替换；否则保留 prod | 决策记录 |

**验收**：

- alice / youmu / remilia 子集 Top1 相对 baseline **+5%** 或 FP 不升  
- negative 100%、combined OOD 配置下 negative 仍 3/3  

**风险**：过拟合弱角色导致其他角色 FP 上升 → 必须全量 58 例回归 gate。

---

### S2-B · 区域索引 + 生成图 gallery（cv-engineer + data-curator）

**问题**：当前 `regional_index` 以官方/同人立绘为主，AI 生成图部位向量分布偏移，部位相似度噪声大。

| 步骤 | 动作 | 产出 |
|------|------|------|
| B1 | 为每个角色增补 **gen-art** 子目录（`data/characters/<role>/gen_art/`） | 每角色 ≥20 张（画师提供或内部生成） |
| B2 | `scripts/11_build_regional_index.py`（或等价）含 gen_art 权重 | `artifacts/regional/` 更新 |
| B3 | `config.yaml` 增加 `regional_index.gen_art_weight`（默认 0.35） | 可 A/B |
| B4 | 对比 S1 `region_evidence` 在 gen-art 探针图上的稳定性 | 人工 + 5 张探针 |

**验收**：

- gen-art 探针上 `exceeded_features` 与人工标注一致率 ≥ 70%  
- 官方立绘回归指标不劣化超过 1 个 FP  

---

### S2-C · 分割质量门控（cv-engineer + backend-architect）

**问题**：rembg 失败时回退 heuristic 框，画师端无感知，部位证据可能错位。

| 步骤 | 动作 | 产出 |
|------|------|------|
| C1 | `AnimeRegionSegmenter` 输出 `segmentation_quality`：`mask_coverage`、`bbox_area_ratio`、`fallback_used` | `src/segmentation.py` |
| C2 | `DetectionResult` + `artist_report` 增加 `segmentation_warning_zh` | API 字段 |
| C3 | 前端画师报告顶部展示黄色提示条 | `demo.js` |
| C4 | 质量低于阈值时，部位证据卡片标注「框选仅供参考」 | UI copy |

**阈值草案**（`config.yaml` → `segmentation.min_mask_coverage: 0.12`）：

- `mask_coverage < 0.12` 或 `fallback_used` → warning  

---

### S2-D · 生成图属性重排（cv-engineer，可选）

**问题**：CLIP tag probe 在 heavy CFG / 多风格生成图上属性漂移，影响 OOD 启发式与 fusion。

| 步骤 | 动作 | 产出 |
|------|------|------|
| D1 | 原型：WD14 或现有 `tag_rerank` 并行输出 `detected_attributes_v2` | 分支 PR |
| D2 | 仅在 `case_type=gen_art` 探针上对比 OOD false accept | 小表 |
| D3 | 默认 **不接入** 生产链，除非 negative 不过且 FP 下降 | 文档结论 |

---

### S2-E · 画师场景评测集（data-curator + qa-validator）

| 步骤 | 动作 | 产出 |
|------|------|------|
| E1 | 新增 `test_img/artist_scenarios/`：库外原创、近邻混淆、高相似需改、selective 边界 | ≥15 张 |
| E2 | 写入 `eval/test_labels.csv`（`case_type=artist`） | 可回归 |
| E3 | `05_eval_regression.py` 分 case_type 报表 | `artifacts/eval/by_case_type.json` |
| E4 | 与 S1 前端「参考案例」tab 联动展示 | `/api/cases?case_type=artist` |

---

## 推荐执行顺序

```mermaid
flowchart LR
  E[ S2-E 评测集 ] --> A[ S2-A 弱角色微调 ]
  E --> B[ S2-B 区域索引 ]
  C[ S2-C 分割门控 ] --> F[ 集成 + 全量回归 ]
  A --> F
  B --> F
  D[ S2-D 可选 ] -.-> F
  F --> G[ 更新 ROADMAP / 生产决策 ]
```

1. **S2-E**（1–2 天）：先有可测场景  
2. **S2-C**（1 天）：低风险、立刻提升 S1 可信度  
3. **S2-B**（2–3 天）：数据就绪后重建 regional  
4. **S2-A**（需 GPU，2–4 天）：最后做，用全量 gate  
5. **S2-D**：并行 spike，不阻塞上线  

---

## 角色分工

| Agent | S2 主责 |
|-------|---------|
| ml-researcher | S2-A 微调、阈值、回归对比 |
| cv-engineer | S2-B 区域索引、S2-C 分割、S2-D 原型 |
| data-curator | gen_art 数据、artist 评测集、manifest |
| qa-validator | 分 case_type 指标、双盲复核争议例 |
| backend-architect | API `segmentation_quality`、配置加载 |
| frontend-dev | 分割警告 UI、artist 案例 tab |
| legal-analyst | 画师场景说明文案、报告免责声明复审 |

---

## 全量回归 Gate（S2 合并前必过）

| 指标 | 基线（`20260707_123548_H_finetuned` + combined OOD） | S2 合并条件 |
|------|------------------------------------------------------|-------------|
| Top1 | 80% (58 cases) | ≥ 80% |
| negative recall | 100% (3/3) | 100% |
| IN_LIBRARY_FP | 15 | ≤ 16 |
| selective_reject 占比 | 记录 baseline | 上升需 qa 签字 |

命令：

```bash
python scripts/05_eval_regression.py --scheme H_finetuned
python scripts/19_compare_ood_schemes.py
```

---

## 交付物 checklist

- [ ] `docs/S2-PLAN.md`（本文）  
- [ ] `segmentation_quality` API + 前端警告  
- [ ] gen_art regional 索引重建脚本与配置  
- [ ] `test_img/artist_scenarios/` + labels  
- [ ] 弱角色微调实验报告 `artifacts/eval/s2_weak_roles.json`  
- [ ] ROADMAP 更新：S2 完成项勾选  

---

## 预估工期

| 包 | 工时（人天） | 依赖 |
|----|-------------|------|
| S2-E | 1–2 | 画师样张 |
| S2-C | 1 | 无 |
| S2-B | 2–3 | gen_art 数据 |
| S2-A | 2–4 | GPU |
| S2-D | 1–2（可选） | 无 |
| 集成回归 | 1 | 全部 |

**合计**：约 **7–12 人天**（含可选 D）；GPU 可用时 A 与 B 可部分并行。

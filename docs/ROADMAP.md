# 项目推进方案（2026-07-06）

## 一、当前状态快照

| 维度 | 状态 | 指标 |
|------|------|------|
| 视觉筛查引擎 | ✅ 可用 | Top1 80%, Top3 90.9% |
| 部位特征风险 | ✅ 主路径（特征优先） | 外 IP 误报口径已压住；P1 阈值回摆中 |
| OOD 库内判定 | ⚠️ 咨询 KPI | IN_LIBRARY_FP≈16（特征优先下不阻塞交付） |
| Composite 复合图 | ❌ 关闭 | precision-first |
| 弱角色识别 | ⚠️ 延期 | alice 20%, youmu/remilia 40% → 见 `docs/FUTURE-WORK.md` |
| Web + 演示 UI | ✅ | `/detect`、画师报告、预热 `/warmup` |
| 延期项 | 📋 | `docs/FUTURE-WORK.md`（P2） |

---

## 二、legal-analyst：二次元侵权案例要点

### 司法共识（可嵌入系统）

1. **保护客体**：动漫角色形象作为美术作品受保护；游戏角色可整体或拆分元素分别保护（[上海金山「崩坏ONLY」案](https://www.hshfy.sh.cn/shfy/web/xxnr.jsp?pa=aaWQ9MTAyMDQ0Njk2OSZ4aD0xJmxtZG09bG01MTkPdcssz&zd=xwxx)）。
2. **认定标准**：接触 + 实质性相似；比对方法为整体观察 + 抽象检测（剔除思想/公有领域后比表达）。
3. **比对要素**：人物造型、服饰、色彩搭配、面部特征、线条构图——与本项目 `regional_hits` + `forensic_metrics` 对齐。
4. **思想/表达边界**：通用服装款式、发色大类等公有领域元素不构成侵权；独创性组合特征才受保护（与 `generic_filter` 逻辑一致）。
5. **AI 生成场景**：[广州互联网法院奥特曼案](https://www.21jingji.com/article/20240226/herald/133a6c2f9c0b045899e4dea10c5778eb.html)（2024）确立：AI 生成保留独创性表达 → 复制权/改编权侵权；平台须采取关键词过滤等技术措施。
6. **同人/二创**：[金庸诉江南案](https://pdf.hanspub.org/ds_1081936.pdf) 二审转向：人物群像的名称、特征、关系组合可受保护——系统对 composite 多角色检测有法律依据。
7. **商业滥用**：[动漫形象成人用品案](http://www.lungtinlegal.com/Content/2026/01-14/1533080301.html)（2025 十大文娱法事例）：高度近似角色形象用于商品宣传 → 著作权 + 不正当竞争。

### 对本项目的映射

| 司法要素 | 系统模块 | 待补强 |
|----------|----------|--------|
| 实质性相似 | feature_risk + scoring | ✅ |
| 几何细节比对 | forensic_metrics + judicial_defaults | ✅ |
| 思想/表达过滤 | generic_filter | ✅ |
| 判例可追溯 | case-matching skill | ⏳ 建 data/cases/ |
| AI 生成场景 | OOD + 生成图检测 | ⚠️ 加强 letterbox 路径 |
| 免责声明 | disclaimer 字段 | ✅ |

### 报告措辞规范（legal-analyst 审定）

- 用「风险提示」「相似度筛查」，禁止「侵权认定」「违法」
- 引用判例须带案号/法院，无匹配写「需人工复核」
- 几何超阈标注「超过参考 risk_delta，非司法终局」

---

## 三、ml-researcher：alice / youmu 微调方案

### 问题诊断

| 角色 | Top1 | 主要混淆对象 |
|------|------|-------------|
| alice_margatroid | 20% (1/5) | flandre, izayoi, artoria |
| konpaku_youmu | 40% (2/5) | artoria, izayoi |

### 已执行

- 更新 `eval/hard_pairs.json`：新增 alice↔patchouli/remilia、youmu↔reimu/sanae
- 建议微调参数：`hard_neg_weight=0.35`, `hard_neg_margin=0.40`, `epochs=4`

### 执行命令

```powershell
.\.venv\Scripts\Activate.ps1
python scripts/07_finetune_clip.py --epochs 4 --hard-neg-weight 0.35 --hard-pairs eval/hard_pairs.json
python scripts/08_build_finetuned_index.py --multimodal-alpha 1.0
python scripts/10_build_regional_index.py --artifacts-dir artifacts/finetuned
python scripts/05_eval_regression.py --scheme H_finetuned --compare artifacts/eval/baseline_H_finetuned.json
```

### 验收标准

- alice Top1 ≥ 60%（当前 20%）
- youmu Top1 ≥ 60%（当前 40%）
- negative 通过率保持 100%
- IN_LIBRARY_FP 不回升

**CPU 微调结果（2026-07-06，2 epoch）**：流水线成功，但**不建议采纳新权重**。

| 指标 | 微调前 (OOD放松) | 微调后 |
|------|-----------------|--------|
| Top1 | 80% | **65.5%** ↓ |
| alice | 20% | **60%** ↑ |
| youmu | 40% | 40% |
| negative | 100% | **66.7%** ↓ |
| IN_LIBRARY_FP | 15 | **29** ↑ |

新模型已覆盖 `artifacts/finetuned/`。建议从 `anime-compliance` 备份恢复旧索引，或 GPU 上 4 epoch 重训后再评估。

---

## 四、OOD 参数调整（已应用）

```yaml
ood:
  gallery_anchor_similarity: 0.96      # 原 0.975
  min_nearest_gallery_similarity: 0.80 # 原 0.84
  nearest_mismatch_min_top1: 0.80      # 原 0.82
  nearest_mismatch_min_nearest: 0.80   # 原 0.84
```

目标：IN_LIBRARY_FP 从 29 降至 <10，同时 negative 保持 100%。

**复测结果（2026-07-06）**：IN_LIBRARY_FP **29 → 15**，in_scope **47.3% → 72.7%**，negative 仍 **100%**，总失败 **38 → 24**。可接受；若需 <10 可再将 `gallery_anchor_similarity` 调至 0.95。

---

## 五、前端差距评估

### 已有

- `POST /detect` 返回完整 JSON（30+ 字段）
- `GET /health` 健康检查
- 推理引擎、报告模板（skill）、法律免责声明

### 距可商用前端还差

| 优先级 | 工作项 | 估时 | 说明 |
|--------|--------|------|------|
| P0 | 上传页面 | 2–3 天 | 拖拽上传 + 调用 /detect |
| P0 | 结果可视化 | 3–5 天 | risk_level 标签、regional_hits 表格、forensic 对比条 |
| P0 | 免责声明页脚 | 0.5 天 | 固定文案，不可关闭 |
| P1 | 历史记录 | 2 天 | 本地或后端存 infer_results |
| P1 | 批量上传 | 2 天 | 对接 batch API 或循环 /detect |
| P1 | 报告导出 | 1 天 | Markdown/PDF 下载 |
| P2 | 案例查询页 | 3–5 天 | 依赖 data/cases/ 判例库 |
| P2 | 用户认证 + 套餐 | 5–7 天 | SaaS 商业化 |
| P2 | 异步批量任务 | 3 天 | `/detect/batch` + 轮询状态 |

### 技术选型建议

- **最快路径**：FastAPI 静态页（HTMX + Tailwind）内嵌 `app/static/`，单仓库部署
- **完整 SaaS**：Next.js 前端 + 现有 FastAPI 后端
- **关键**：先不做案例库 UI，先把单张检测 + 报告可视化跑通

### 前端可开工条件

- [x] API 稳定返回 JSON
- [ ] OOD 误拒修到可接受（回归复测中）
- [ ] alice/youmu Top1 提升到 ≥60%（微调中）
- [ ] 报告模板定稿（`/report-generator` template 已有）

**结论：引擎再收敛 1 轮（OOD + 微调）后即可并行启动 P0 前端，约 1–2 周可出 MVP。**

---

## 六、推进路线图（4 周）

```mermaid
gantt
    title 阶段2收尾 + 前端启动
    dateFormat YYYY-MM-DD
    section 引擎
    OOD复测           :a1, 2026-07-06, 1d
    alice/youmu微调   :a2, 2026-07-06, 2d
    更新baseline      :a3, after a2, 1d
    section 法律
    判例库schema      :b1, 2026-07-08, 3d
    白皮书第1章       :b2, after b1, 2d
    section 前端
    上传+结果页MVP    :c1, 2026-07-09, 5d
    批量+导出         :c2, after c1, 3d
    section 运营
    每周回归Automation :d1, 2026-07-13, 1d
```

### 每周你在 Cursor 里说什么

| 周 | 对话指令 |
|----|----------|
| W1 | 「跑 OOD 复测 + alice/youmu 微调，更新 baseline」 |
| W2 | 「frontend-dev 做上传页和结果可视化，对接 /detect」 |
| W3 | 「legal-analyst 建 data/cases/ 前 10 条判例，接 case-matching」 |
| W4 | 「qa-validator 双盲测试 + tech-writer 白皮书初稿」 |

---

## 七、配置变更记录

| 文件 | 变更 |
|------|------|
| `config.yaml` | OOD 四项阈值放松 |
| `eval/hard_pairs.json` | +4 对 alice/youmu hard negatives |

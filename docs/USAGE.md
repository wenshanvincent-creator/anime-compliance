# 常用指令与使用方法

## 一、环境准备（首次）

```powershell
cd C:\Users\wensh\Desktop\cursor\my_team
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install rembg onnxruntime
```

每次新开终端先激活：

```powershell
.\.venv\Scripts\Activate.ps1
```

---

## 二、日常推理（最常用）

### 单张图片检测

```powershell
# 默认方案 H_finetuned，JSON 保存到 artifacts/infer_results/
python scripts/03_infer.py --image "test_img/生成hakurei_reimu图片.png"

# 路径含括号必须加引号
python scripts/03_infer.py --scheme H_finetuned --image "test_img\alice_margatroid\a(1).png" --show-all
```

### 交互模式（连续测多张，模型只加载一次）

```powershell
python scripts/03_infer.py --interactive
```

### 批量文件夹

```powershell
python scripts/03_infer.py --image-dir test_img --json-out artifacts/batch_results.json
```

### 启动 Web API

```powershell
uvicorn app.main:app --reload
# 浏览器或 curl POST /detect 上传图片
```

---

## 三、评测与回归（改模型/阈值后必跑）

```powershell
# 全量回归（~65 用例）
python scripts/05_eval_regression.py --scheme H_finetuned

# 只看失败用例
python scripts/05_eval_regression.py --scheme H_finetuned --failures-only

# 写 baseline（确认指标满意后）
python scripts/05_eval_regression.py --scheme H_finetuned --write-baseline artifacts/eval/baseline_H_finetuned.json

# 与 baseline 对比
python scripts/05_eval_regression.py --scheme H_finetuned --compare artifacts/eval/baseline_H_finetuned.json --failures-only
```

### 方案横向对比（A–J）

```powershell
python scripts/06_compare_schemes.py
```

---

## 四、数据与索引维护

```powershell
# 检查 11 角色图片与 tag 配对
python scripts/00_check_data.py

# 重建 manifest（gallery/query 划分）
python scripts/01_build_manifest.py

# 重建 FAISS 索引
python scripts/02_build_index.py

# 重建部位特征 index（改 feature_risk 后）
python scripts/10_build_regional_index.py --artifacts-dir artifacts/finetuned

# 校准几何参考值
python scripts/11_calibrate_forensic_references.py

# 更新测试标签
python scripts/bootstrap_test_labels.py --curated --force
```

---

## 五、法医几何冒烟测试

```powershell
python scripts/13_forensic_smoke_test.py --scheme H_finetuned --image "test_img\k(1).jpg"
```

关注输出：泪痣 `tear_mole_y_px`、发梢弧度 `hair_tip_arc_deg` 等 vs `judicial_defaults`。

---

## 六、在 Cursor 里用 AI 团队

### Slash 命令（Agent 输入框输入 `/` 选择）

| 命令 | 什么时候用 |
|------|-----------|
| `/visual-feature-extract` | 提取单张图的部位+几何特征 |
| `/similarity-scoring` | 查与 11 角色的相似度 |
| `/report-generator` | 从 JSON 生成 Markdown 报告 |
| `/legal-review` | 检查报告法律措辞 |
| `/threshold-calibration` | 调阈值并跑回归 |
| `/model-eval-ab-test` | 对比 baseline 或 schemes |
| `/batch-assessment` | 批量评估整个文件夹 |
| `/case-db-sync` | 同步 manifest / 测试用例 |
| `/data-annotation` | 管理 test_labels.csv |
| `/feature-dictionary` | 查特征定义与阈值表 |

### 指定专家 Agent（自然语言即可）

```
用 cv-engineer 分析 test_img 里 hakurei_reimu 的部位特征为什么没触发 high
用 ml-researcher 对比 H_finetuned 与 baseline 的 negative 误报率
用 legal-analyst 审查 reports/ 下最新报告的措辞
用 qa-validator 跑完整回归并列出 failures-only
```

### 端到端一条龙

```
对 test_img/生成hakurei_reimu图片.png 依次执行：
/visual-feature-extract → /similarity-scoring → /report-generator → /legal-review
```

### @ 引用文件

在 Agent 里 `@config.yaml`、`@src/retriever.py`、`@eval/test_labels.csv` 让 AI 带着上下文回答。

---

## 七、输出文件在哪

| 产物 | 路径 |
|------|------|
| 单张推理 JSON | `artifacts/infer_results/<文件名>.json` |
| 批量结果 | `artifacts/batch_results.json` |
| 回归报告 | `artifacts/eval/runs/*.json` |
| baseline | `artifacts/eval/baseline_H_finetuned.json` |
| Markdown 报告 | `reports/`（由 `/report-generator` 生成） |
| 训练数据 | `data/characters/<角色名>/images/` |

---

## 八、关键配置位置

| 改什么 | 改哪里 |
|--------|--------|
| 训练数据路径 | `config.yaml` → `characters_dir` |
| 部位 CLIP 阈值 | `config.yaml` → `feature_risk.regional_thresholds` |
| 几何阈值（泪痣 5px 等） | `config.yaml` → `forensic_features.judicial_defaults` |
| 推理方案 | `config.yaml` → `inference.scheme` 或 `--scheme` |
| 修改建议文案 | `configs/character_hints.json` |
| 测试用例 | `eval/test_labels.csv` |

---

## 九、Pro 计划省钱提示

- 日常用 **Auto / Composer**，别全程手选 Opus
- 长探索用 **Subagent**（如 explore）隔离上下文
- 重复流程用 **Skill**（`/report-generator`）而非每次重述
- Rules 保持精简，详细知识放 skills/docs

---

## 十、常见问题

**Q: 推理报找不到索引？**  
A: 确认 `artifacts/finetuned/` 存在；否则按 `docs/MIGRATION.md` 重建索引。

**Q: characters 数据在哪？**  
A: `data/characters/` 是 junction，实际文件仍在 `model_training/characters`。

**Q: 改了阈值怎么验证？**  
A: 改 `config.yaml` → `python scripts/05_eval_regression.py --scheme H_finetuned --compare artifacts/eval/baseline_H_finetuned.json`

**Q: 输出能当法律证据吗？**  
A: 不能。所有 JSON 含 disclaimer：「不构成法律意见或侵权认定。」

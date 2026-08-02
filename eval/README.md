# Eval 回归测试集

## 谁能自动标、谁要人工标

| 字段 | 自动（路径/文件名） | 需人工 |
|------|---------------------|--------|
| `expected_character` | 文件夹名 = `character_labels` 中的角色 | 根目录杂图、别名文件夹 |
| `case_type=single` | 普通 `{a-z}(n).png` | — |
| `case_type=composite` | 文件名含 `composite` | `expect_implicated` 涉及哪些角色 |
| `case_type=negative` | 文件名含 `negative` | 确认确实不应命中任一角色 |
| `enabled` | 映射成功 → true | 映射失败 → false，改完再启用 |

**不能靠模型读图自动当 ground truth**：推理 Top1 只能做 sanity check，不能写进 labels。

## 快速开始

```powershell
cd C:\Users\wensh\Desktop\CS\Track-CV\anime-compliance
.\.venv\Scripts\Activate.ps1

# 1. 从 test_img 扫描生成 CSV（11 角色 × 5 张 + 5 融合 + 3 负例）
python scripts/bootstrap_test_labels.py --curated --force

# 2. 用 Excel/编辑器改 needs_review=true 的行（尤其 composite 的 expect_implicated）

# 3. 跑回归
python scripts/05_eval_regression.py --scheme H_finetuned --write-baseline artifacts/eval/baseline_H_finetuned.json

# 4. 改代码/阈值后再跑并对比（分桶输出）
python scripts/05_eval_regression.py --scheme H_finetuned --compare artifacts/eval/baseline_H_finetuned.json --failures-only
```

## Hard negative 微调

```powershell
python scripts/07_finetune_clip.py --epochs 4 --batch-size 16
python scripts/08_build_finetuned_index.py --multimodal-alpha 1.0
python scripts/10_build_regional_index.py --artifacts-dir artifacts/finetuned
python scripts/05_eval_regression.py --scheme H_finetuned --compare artifacts/eval/baseline_H_finetuned.json
```

或一键：`python scripts/09_run_finetune_pipeline.py`  
Hard pairs：`eval/hard_pairs.json`（按回归混淆对更新）

## CSV 字段

- `image_path`：相对项目根，如 `test_img/alice_margatroid/a(2).png`
- `expected_character`：11 角色之一；负例用 `_none_`
- `case_type`：`single` | `composite` | `negative`
- `expect_composite`：`true` / `false`
- `expect_implicated`：复合 case 期望角色，分号分隔，如 `artoria_pendragon_(fate);alice_margatroid`
- `enabled`：是否参与 eval（`false` 跳过）
- `needs_review`：提醒人工复核，不影响 eval
- `label_source`：`auto_folder` | `auto_filename` | `manual`
- `notes`：自由备注

## 用 Excel 编辑 CSV

请 **另存为 → CSV UTF-8（逗号分隔）**，不要存成普通 CSV（Windows 会变成 GBK 导致解码失败）。  
脚本已兼容 GBK，但 UTF-8 更稳。

短文件夹名可在 `eval/folder_aliases.json` 里映射，例如 `kachiya_sanae` → `kochiya_sanae`。

## 输出

- 每次运行：`artifacts/eval/runs/<timestamp>_H_finetuned.json`
- 基线：`artifacts/eval/baseline_H_finetuned.json`

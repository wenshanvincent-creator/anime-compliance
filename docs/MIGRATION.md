# 从 anime-compliance 迁入指南

## 状态：✅ 已完成（2026-07-06）

- 代码、artifacts、test_img、eval 已从 `anime-compliance` 复制到本 workspace
- 训练数据通过 **junction** 挂载：`data/characters` → `model_training/characters`（约 9GB，不重复拷贝）
- `config.yaml` → `characters_dir: "data/characters"`

## 训练数据说明

11 个角色目录均已联接：

```
alice_margatroid, artoria_pendragon_(fate), flandre_scarlet, hakurei_reimu,
hatsune_miku, izayoi_sakuya, kirisame_marisa, kochiya_sanae, konpaku_youmu,
patchouli_knowledge, remilia_scarlet
```

若需**完全拷贝**（脱离原路径、可打包 git-lfs）：

```powershell
cmd /c rmdir data\characters
Copy-Item -Recurse "C:\Users\wensh\Desktop\CS\Track-CV\model_training\characters" data\characters
```

## 虚拟环境

```powershell
cd C:\Users\wensh\Desktop\cursor\my_team
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -r requirements-forensic.txt
pip install rembg onnxruntime
```

## 验证流水线

```powershell
python scripts/00_check_data.py
python scripts/05_eval_regression.py --scheme H_finetuned
python scripts/13_forensic_smoke_test.py --scheme H_finetuned --image "test_img\k(1).jpg"
```

## 若无 artifacts

```powershell
python scripts/01_build_manifest.py
python scripts/02_build_index.py
python scripts/07_finetune_clip.py --epochs 4
python scripts/08_build_finetuned_index.py
python scripts/10_build_regional_index.py --artifacts-dir artifacts/finetuned
python scripts/11_calibrate_forensic_references.py
```

## AI 团队

见 `docs/AI-TEAM.md` 与 `docs/USAGE.md`

# 数据目录

## `characters/`（训练集，junction）

通过 Windows 目录联接挂载到：

```
C:\Users\wensh\Desktop\CS\Track-CV\model_training\characters
```

11 角色 × ~507 图 + tag，共 5577 条记录。配置见 `config.yaml` → `characters_dir: "data/characters"`。

**重建 junction**（换机器或 junction 丢失时）：

```powershell
cmd /c mklink /J "data\characters" "C:\Users\wensh\Desktop\CS\Track-CV\model_training\characters"
```

## `splits/`（构建产物）

`manifest.csv` 由 `python scripts/01_build_manifest.py` 生成，已在 `.gitignore` 中。

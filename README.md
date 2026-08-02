# Anime Compliance（简化版）

针对 11 个参考角色的视觉相似度筛查与修改提示。输出为**风险提示**，非法律侵权判定。

## 数据格式

```
characters/
  hakurei_reimu/
    metadata.jsonl          # 每行: post_id, tags, character_dir
    images/
      7644368.jpg           # 与 7644368.txt 同编号
      7644368.txt           # Danbooru 风格 tag
```

## 快速开始

```powershell
cd C:\Users\wensh\Desktop\CS\Track-CV\anime-compliance
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 0. 检查图片与 tag 是否一一配对
python scripts/00_check_data.py

# 1. 扫描数据并划分 gallery/query
python scripts/01_build_manifest.py

# 2. 提取 embedding 并建 FAISS 索引
python scripts/02_build_index.py
python scripts/02b_build_tag_profiles.py

# 3. 单张推理（路径含括号时必须成对引号）
python scripts/03_infer.py --image "test_img/生成hakurei_reimu图片.png"
python scripts/03_infer.py --image "test_img/alice_margatroid/a(1).png" --show-all

# JSON 默认保存到 artifacts/infer_results/<文件名>.json
# 评测报告在 artifacts/eval_report.json

# 批量：整个文件夹
python scripts/03_infer.py --image-dir test_img --json-out artifacts/batch_results.json

# 交互模式：模型只加载一次，可连续测多张
python scripts/03_infer.py --interactive

# 4. 在 query 集上评测
python scripts/04_eval.py

# 7. 微调 CLIP（11 分类 + tag 对齐损失）
python scripts/07_finetune_clip.py --epochs 4

# 8. 用微调权重重建索引
python scripts/08_build_finetuned_index.py
python scripts/08_build_finetuned_index.py --multimodal-alpha 0.85 --out-dir artifacts/finetuned_mm

# 10. 局部位 index（anime-seg + CLIP，加新角色后 rebuild 即可）
pip install rembg onnxruntime
python scripts/10_build_regional_index.py --artifacts-dir artifacts/finetuned

# 推理时会输出 composite_triggered / implicated_characters / regional_hits
python scripts/03_infer.py --scheme H_finetuned --image "test_img\k(1).jpg" --show-all

# 单张指定方案
python scripts/03_infer.py --scheme C_attr_bonus --image "test_img\kachiya_sanae\k(1).jpg" --show-all
python scripts/03_infer.py --scheme F_max_distinctive --image "test_img\alice_margatroid\a(1).png" --show-all
```

## 配置

编辑 `config.yaml` 修改数据路径、模型与阈值。

## Online deploy (GitHub Pages + Render)

See [docs/DEPLOY.md](docs/DEPLOY.md):

1. Upload runtime weights to Hugging Face Hub (`scripts/20_upload_runtime_bundle.py`)
2. Deploy Docker API on Render (`Dockerfile`, set `RUNTIME_REPO_ID`)
3. Set `API_BASE` in `deploy/config.js` and enable GitHub Pages (Actions workflow)

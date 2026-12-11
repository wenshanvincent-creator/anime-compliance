# Anime Compliance

Visual similarity and out-of-distribution (OOD) screening tool for original and AI-assisted illustrations. Flags works that closely resemble one of 11 reference characters, assigns a risk level, and points out which regions to modify before publishing.

Developed as my individual research project in the Computer Vision track of **Generation-AI @ Stanford Center at Peking University (SCPKU)** (May–Sep 2026; Advisor: Baitao Gong; overall evaluation 96.1/100, final paper 93/100).

<!-- Drop a screenshot of the risk-flagging UI or example output here:
![Anime Compliance Demo](docs/demo.png)
-->

## Motivation

Original creators and illustrators often run into unexpected IP similarity disputes without knowing which specific visual region (hair silhouette, outfit, color palette, pose) triggers the overlap. Simple global cosine similarity either misses local copying or throws too many false alarms on unrelated characters and non-character images (such as landscapes).

## Method

```text
Input Illustration
   -> Foreground Segmentation (isolate character from background)
   -> Regional CLIP Embeddings + Fine-Tuned CLIP Backbone
   -> Multi-Layer OOD Signals (separate unknown characters & landscapes from 11 reference IPs)
   -> Geometric Late Fusion -> Risk Level + Region Modification Suggestions
```

## Key Engineering Finding

- Tightening thresholds to cut false alarms between different IPs caused more landscape / non-character inputs to fail.
- Adding **geometric late fusion** over regional CLIP + multi-layer OOD signals improved this trade-off: it caught more medium- and high-risk cases and lowered selective rejection while keeping Top-1 accuracy unchanged.

## Scope & Contributions

- **My work:** problem framing, dataset collection, training/evaluation scripts, OOD and late-fusion experiments, and the FastAPI/Python backend.
- **Frontend & deployment:** frontend scaffolded with Cursor; deployed on GitHub Pages and Render.

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run inference / evaluation (update path to match repo layout)
# python eval.py --config configs/default.yaml
```

---

## Previous README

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


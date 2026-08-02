# 延期工作（P2）· 不阻塞当前交付

> 更新：2026-07-14  
> 当前交付口径：**特征优先 + precision-first 演示系统**（见全量回归 `artifacts/eval/runs/20260714_feature_first_final.json`）。  
> 下列项明确**延期**，写入未来工作，不作为本轮时限内必做。

---

## 1. 弱角色 GPU 微调（alice / youmu / remilia）

| 项 | 说明 |
|----|------|
| 现状 | Top1：alice 20%、youmu/remilia 40% |
| 做法 | GPU 上 `07_finetune_clip.py` + hard_pairs，重建 index / regional |
| 为何延期 | CPU 微调已验证会伤 Top1；需 GPU 与全量回归 gate |
| 验收 | 弱角色 Top1 ≥60%，全库 Top1 ≥80%，外 IP 特征误报不升 |

详见原 `docs/S2-PLAN.md` → S2-A。

---

## 2. 部位 Patch 重训（5 region 作为输入）

| 项 | 说明 |
|----|------|
| 动机 | 进一步降低外 IP 部位误报、提高真相似召回 |
| 做法 | 冻结或轻量微调 regional encoder；hard-negative 来自 `_ood` |
| 为何延期 | 成本高；P1 阈值回摆 + 组合规则已优先解决误报 |
| 前置 | 先有稳定探针集（库内应报警 / 外 IP 不应报警） |

详见 `docs/S2-PLAN.md` → S2-B（部分重叠）。

---

## 3. 分割质量门控

| 项 | 说明 |
|----|------|
| 做法 | `segmentation_quality`（mask_coverage / fallback）写入 API 与画师报告警告 |
| 为何延期 | 不影响主演示路径；rembg 失败时已有 heuristic 回退 |
| 参考 | `docs/S2-PLAN.md` → S2-C |

---

## 4. 司法判例库 / case-matching

| 项 | 说明 |
|----|------|
| 现状 | `judicial_defaults` + 免责声明已就绪；`data/cases/` 未建 |
| 为何延期 | 演示可不依赖判例条目；禁止编造案号 |
| 交付替代 | 报告中无匹配时写「需人工复核」 |

---

## 5. 批量导出 PDF / 正式报告模板

| 项 | 说明 |
|----|------|
| 现状 | 已有 Markdown 导出（`POST /report`、前端导出按钮） |
| 延期 | PDF 排版、机构抬头、批量打包 |
| 替代 | 演示用 Markdown 即可 |

---

## 6. 仍建议时限外尽快做（非本文件阻塞项）

**P0 已完成（2026-07-14）**：软提示 `soft_tips`、上传模式原创/同人、`docs/DEMO.md` + 页内「演示说明」Tab。

若答辩后还有余力，优先：弱角色 GPU 微调（上文 §1）与部位阈值小幅 A/B。

---

## 主 KPI（交付看这些）

| KPI | 目标 |
|-----|------|
| Top1 | ≥ 80% |
| Feature FP control（画师报警口径） | 尽量 100%，至少不显著回退 |
| Negative / other_ip | 100%（特征优先口径） |
| IN_LIBRARY_FP | **咨询指标**，不阻塞交付 |

命令：

```powershell
python scripts/05_eval_regression.py --scheme H_finetuned
```

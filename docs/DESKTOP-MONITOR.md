# 创作监控桌面端（python -m desktop）
#
# 流程：选窗口 → 定时截客户区 → POST /detect → medium/high 弹窗 + 屏幕标注 → 打开报告页
#
# 启动（需已激活 .venv）：
#   python -m desktop
#
# 也可先单独起 API：
#   uvicorn app.main:app --host 127.0.0.1 --port 8000
#   再 python -m desktop（会复用已有服务）
#
# 配置保存在 %LOCALAPPDATA%\AnimeCompliance\monitor.json
# 告警 JSON：%LOCALAPPDATA%\AnimeCompliance\alerts\
# 报告页：http://127.0.0.1:8000/monitor/report?id=<alert_id>

## 设置项

| 项 | 说明 |
|----|------|
| 目标窗口 | 按标题列出可见顶层窗（如「画图3d」） |
| 间隔 | 最少 30 秒，默认 60（单张推理约 20–30s，过短会跳过叠单） |
| 告警等级 | medium+high 或仅 high |
| 用途 | original / doujin（透传 upload_mode） |

## 行为

- **单飞**：上一张未推理完则跳过本拍
- **去重**：同 risk + 角色 + 部位指纹，默认 10 分钟冷却
- **selective_reject**：不弹窗（precision-first）
- **窗口最小化**：跳过，托盘状态提示等待可见
- **标注层**：在目标窗客户区上画 exceeded 部位框，默认约 12 秒后消失

## 依赖

见 `requirements.txt` 中 `mss` / `pystray` / `pywin32`。

## 免责声明

本结果为视觉相似度辅助提示，不构成法律意见或侵权认定。

"""One-off: infer 3 negatives + full regression, write combined log."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "regression_check_output.txt"
PY = ROOT / ".venv" / "Scripts" / "python.exe"
if not PY.exists():
    PY = Path(sys.executable)

cmds = [
    [str(PY), "scripts/03_infer.py", "--image", "test_img/negative (1).png"],
    [str(PY), "scripts/03_infer.py", "--image", "test_img/negative (2).png"],
    [str(PY), "scripts/03_infer.py", "--image", "test_img/negative (3).png"],
    [str(PY), "scripts/12_calibrate_ood.py", "--filter", "other_ip"],
    [
        str(PY),
        "scripts/05_eval_regression.py",
        "--scheme",
        "H_finetuned",
        "--compare",
        "artifacts/eval/baseline_H_finetuned.json",
        "--failures-only",
    ],
]

lines: list[str] = []
for i, cmd in enumerate(cmds, 1):
    lines.append(f"\n{'=' * 60}\nCOMMAND {i}: {' '.join(cmd)}\n{'=' * 60}\n")
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    lines.append(r.stdout or "")
    if r.stderr:
        lines.append("\n[stderr]\n" + r.stderr)
    lines.append(f"\n[exit {r.returncode}]\n")

# Summarize negative JSON ood flags
lines.append("\n" + "=" * 60 + "\nNEGATIVE SUMMARY\n" + "=" * 60 + "\n")
for name in ["negative (1).png", "negative (2).png", "negative (3).png"]:
    p = ROOT / "artifacts" / "infer_results" / name.replace(".png", ".json")
    if p.exists():
        data = json.loads(p.read_text(encoding="utf-8"))
        ood = data.get("ood", {})
        lines.append(
            f"{name}: ood={ood.get('is_unknown')} compliance={data.get('compliance_status')} "
            f"risk={data.get('risk_level')} reasons={ood.get('reasons')}\n"
        )

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("".join(lines), encoding="utf-8")
print(f"Wrote {OUT}")

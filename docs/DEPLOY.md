# Deploy: GitHub Pages + Render (CPU)

Static demo UI on **GitHub Pages**; detection API on **Render** (Docker, free CPU). Weights/indices live on **Hugging Face Hub** and download on first boot.

## Architecture

```
Browser → GitHub Pages (HTML/JS)
                │
                │  API_BASE + CORS
                ▼
         Render FastAPI (CPU)
                │
                ▼
    HF Model Hub runtime pack (~590MB)
```

Desktop tray (`python -m desktop`) stays local-only.

## 1. Upload runtime pack (once, on your PC)

```powershell
.\.venv\Scripts\Activate.ps1
pip install huggingface_hub
huggingface-cli login
python scripts/20_upload_runtime_bundle.py --repo-id YOUR_HF_USER/anime-compliance-runtime
```

Optional: `--private` for a private model repo (then set `HF_TOKEN` on Render).

## 2. Push this GitHub repo

```powershell
git init
git add .
git commit -m "Initial commit: anime compliance screening app"
gh repo create anime-compliance --public --source=. --remote=origin --push
```

If `gh` is missing, create an empty repo on github.com, then:

```powershell
git remote add origin https://github.com/YOUR_GH_USER/anime-compliance.git
git branch -M main
git push -u origin main
```

## 3. Deploy API on Render

1. [render.com](https://render.com) → New → Web Service → connect this GitHub repo.
2. Runtime: **Docker** (uses root `Dockerfile` / `render.yaml`).
3. Environment variables:
   - `RUNTIME_REPO_ID` = `YOUR_HF_USER/anime-compliance-runtime`
   - `HF_TOKEN` = (only if the model repo is private)
   - `CORS_ORIGINS` = `*` (or your Pages URL)
   - Optional China mirror: `HF_ENDPOINT=https://hf-mirror.com`
4. Deploy. Note the URL, e.g. `https://anime-compliance.onrender.com`.
5. Open `/health` — first boot downloads weights + warms the model (several minutes).

Free tier spins down when idle; the next request cold-starts again.

## 4. Point Pages at the API

Edit [`deploy/config.js`](../deploy/config.js):

```js
export const API_BASE = "https://anime-compliance.onrender.com";
```

Commit and push. GitHub Actions workflow [`.github/workflows/pages.yml`](../.github/workflows/pages.yml) publishes `app/static` to Pages and overwrites `js/api_config.js` from `deploy/config.js`.

Enable Pages: repo **Settings → Pages → Source = GitHub Actions**.

Site URL: `https://YOUR_GH_USER.github.io/anime-compliance/`

## 5. Smoke test

1. Open Pages URL → health chip should leave “Service offline”.
2. Click **Warm up model** (or wait for auto warmup).
3. Upload a test image → artist report appears.

Local same-origin (no Pages):

```powershell
uvicorn app.main:app --reload
```

Keep `API_BASE = ""` in `app/static/js/api_config.js` for local use.

## Limits

- Render free: cold start + disk/RAM caps; ~20–30s per detect on CPU is expected.
- Do not commit `artifacts/` or `data/characters/` (already gitignored).
- JSON `disclaimer` field remains the fixed Chinese legal sentence; UI shows English.

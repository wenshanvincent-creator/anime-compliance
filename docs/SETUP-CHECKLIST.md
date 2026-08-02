# Setup checklist (GitHub + online deploy)

You do the steps marked **You**. I can do the rest once `gh` is logged in / remote exists.

## A. Install GitHub CLI (`gh`) — You

1. Open: https://cli.github.com/  
2. Download **Windows** installer → install.  
3. Close and reopen PowerShell (or Cursor terminal).  
4. Verify:

```powershell
gh --version
```

## B. Login GitHub — You

```powershell
gh auth login
```

Choose:

- GitHub.com  
- HTTPS  
- Login with browser  
- Authorize

Check:

```powershell
gh auth status
```

## C. Create repo + push — Me (after B)

Once `gh auth status` works, tell me “已登录”, I will:

```powershell
cd C:\Users\wensh\Desktop\cursor\my_team
gh repo create anime-compliance --public --source=. --remote=origin
git push -u origin cursor/deploy-pages-render
```

(Or you run those two commands yourself.)

## D. Upload model pack — You (one-time, needs local `artifacts/`)

```powershell
.\.venv\Scripts\Activate.ps1
pip install huggingface_hub
huggingface-cli login
python scripts/20_upload_runtime_bundle.py --repo-id YOUR_HF_USER/anime-compliance-runtime
```

## E. Deploy API on Render — You

1. https://render.com → New Web Service → connect GitHub repo  
2. Runtime: Docker  
3. Env:
   - `RUNTIME_REPO_ID` = `YOUR_HF_USER/anime-compliance-runtime`
   - `CORS_ORIGINS` = `*`
4. Copy the service URL (e.g. `https://anime-compliance.onrender.com`)

## F. Point Pages at API — Me or You

Edit `deploy/config.js`:

```js
export const API_BASE = "https://YOUR-SERVICE.onrender.com";
```

Commit + push, then GitHub → Settings → Pages → Source = **GitHub Actions**.

Full detail: [DEPLOY.md](DEPLOY.md)

## Already done locally

- Branch `cursor/deploy-pages-render` with deploy scaffolding commits  
- `Dockerfile`, `render.yaml`, CORS, runtime download, Pages workflow, `docs/DEPLOY.md`  
- No `git remote` yet (blocked until `gh` / repo exists)

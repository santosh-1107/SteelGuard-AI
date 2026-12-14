# Deploying SteelGuard AI

Step-by-step instructions for publishing this project to GitHub and Render.
The repository is already prepared: production config, health probe, and a
headless Git history are in place. What remains needs **your** GitHub and Render
accounts, because this workspace has no credentials for either.

## What is already prepared

| Item | Status |
| --- | --- |
| Git repository | Initialised on branch `main`, one commit, no remote yet |
| `.gitignore` | Excludes caches, venvs, uploads, test reports, datasets, secrets |
| Trained model | Committed: `model/steel_defect_model.keras` (17 MB, under GitHub's 100 MB limit) |
| Thresholds | Committed: `model/thresholds.json` |
| Production server | `gunicorn` in `requirements.txt` |
| Render blueprint | `render.yaml` (build + start commands, health path, env vars) |
| Fallback config | `Procfile` for hosts that read it instead |
| Health check | `GET /healthz` returns model and threshold state |
| Port binding | `$PORT` honoured by both Gunicorn and `app.py` |
| Model fallback | Optional `STEELGUARD_MODEL_URL` download when the binary is absent |

Nothing about the CNN, the thresholds, or the interface changed.

---

## 1. Push to GitHub

This workspace has no GitHub CLI and no credentials, so run these on your own
machine where Git is authenticated. From the project folder that contains
`app.py`:

```bash
git remote add origin https://github.com/<your-username>/SteelGuard-AI.git
git branch -M main
git push -u origin main
```

Create the repository first at <https://github.com/new>:

- **Name:** `SteelGuard-AI`
- **Visibility:** Public (unless you want it private)
- **Initialisation:** leave all boxes **unchecked** — do not add a README,
  `.gitignore`, or licence, because the repository already contains them.

To authenticate the first push, either use a personal access token as the
password (`git config --global credential.helper store` then paste the token) or
install GitHub CLI and run `gh auth login` followed by
`gh repo create SteelGuard-AI --public --source=. --remote=origin --push`.

Verify the push:

```bash
git remote -v
git log --oneline -1
```

Then open the repository in a browser and confirm:

- `model/steel_defect_model.keras` is present and 17 MB.
- `dataset/` shows 429 sample images, not 12,568.
- No `__pycache__`, `.venv`, `uploads/`, or `test-results/` folders.

---

## 2. Deploy on Render

1. Sign in at <https://render.com> and connect your GitHub account.
2. Choose **New → Blueprint**.
3. Select the `SteelGuard-AI` repository. Render reads `render.yaml`.
4. Review the service and confirm.

Render then runs:

```
build: pip install --upgrade pip && pip install -r requirements.txt
start: gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 180
```

### Plan requirement — read this before choosing an instance

Loading TensorFlow 2.16 and the CNN costs about **510 MB idle** and about
**550 MB** while serving a Grad-CAM request, measured in the dev workspace.

Render's current web-service plans (verified on render.com/pricing):

| Plan ID in `render.yaml` | RAM | Price | Works? |
| --- | --- | --- | --- |
| `free` | 512 MB | $0 | No — OOM on model load |
| `0.5c-512mb` | 512 MB | $7/mo | No — OOM on model load |
| `1c-2g` | 2 GB | $25/mo | **Yes** — what `render.yaml` requests |

Note that Render's older "Starter" label referred to the **512 MB** instance, not
2 GB. The blueprint uses the explicit plan ID `1c-2g` so there is no ambiguity.
If you only want to see the build succeed, set `plan: free` temporarily and
expect the analysis request to fail with a 502.

### Without the blueprint

Create **New → Web Service**, connect the repository, and set:

| Setting | Value |
| --- | --- |
| Runtime | Python 3 |
| Build command | `pip install -r requirements.txt` |
| Start command | `gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 180` |
| Health check path | `/healthz` |

Environment variables:

| Key | Value |
| --- | --- |
| `PYTHON_VERSION` | `3.11.9` |
| `STEELGUARD_WARM_MODEL` | `1` |
| `TF_CPP_MIN_LOG_LEVEL` | `3` |

Do **not** set `STEELGUARD_MODEL_URL` — the model is in the repository.

---

## 3. Verify the deployment

Replace `<app>` with your Render hostname.

```bash
curl https://<app>.onrender.com/healthz
```

Success looks like:

```json
{"status":"healthy","model_ready":true,"model_path_present":true,
 "thresholds":{"1":0.85,"2":0.9,"3":0.55,"4":0.81},
 "thresholds_tuned":true,"metrics_loaded":true}
```

`"status":"degraded"` means the model did not load; check the Render logs for the
reason. The app stays up and reports the problem instead of crashing.

Then in the browser:

1. The dashboard loads and the status chip says **Model ready**.
2. Upload a strip, for example `dataset/train_images/012f26693.jpg`.
3. Expect class 3 ≈ **76.0%** and class 4 ≈ **94.2%**, both flagged, and the
   verdict **Defect Detected**.
4. Confirm the footer reads `Tuned thresholds 0.85 / 0.90 / 0.55 / 0.81`.
5. Switch Grad-CAM tabs and confirm the overlay changes per class.
6. Check the browser console for errors and the Render log for a 500.

Cold starts: after an idle period the instance sleeps and the first request can
take 30–60 seconds while TensorFlow imports.

---

## 4. If you keep the model out of Git

The 17 MB file is fine for GitHub, so this is optional. If you prefer to host
binaries elsewhere (for example a GitHub Release asset, S3, or Cloudflare R2):

1. Upload `steel_defect_model.keras` and copy its direct download URL.
2. Add `STEELGUARD_MODEL_URL` to the Render environment.
3. Optionally add `STEELGUARD_MODEL_SHA256` so a corrupted download is rejected.
4. Remove the file from Git if you want it out of history:

   ```bash
   git rm --cached model/steel_defect_model.keras
   printf 'model/*.keras\n' >> .gitignore
   git commit -m "Download the model at startup instead of committing it"
   ```

At boot the app downloads the file once, verifies the optional checksum, and
then loads it exactly as before. Predictions are unchanged — this only moves the
bytes. A Release asset is the simplest option because it is free, versioned, and
served over HTTPS.

---

## 5. Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| Build fails on `tensorflow-cpu` | Confirm `PYTHON_VERSION=3.11.9`. Do not loosen the Keras pin; 3.16 breaks the dataset loader. |
| 502 on the first upload | Instance ran out of memory. You need a plan with at least 1 GB — use `1c-2g` (2 GB), not a 512 MB or Free instance. |
| `/healthz` says `degraded` | The model file is missing or Keras could not deserialise it. Check the log line after "Model unavailable". |
| `Could not load the model` in the UI | Custom loss not registered. `steelguard/inference.py` imports `steelguard.model` before loading; confirm it was not removed. |
| Thresholds show 0.50 | `model/thresholds.json` did not deploy. Confirm it is tracked: `git ls-files model/`. |
| Styles missing on stage Wi-Fi | Bootstrap comes from a CDN. Download it locally if the venue has no internet. |
| Slow first response | TensorFlow import plus model load. `STEELGUARD_WARM_MODEL=1` moves this to boot. |

---

## 6. Local production test

Reproduce the Render command locally before pushing:

```bash
pip install -r requirements.txt
STEELGUARD_WARM_MODEL=1 gunicorn app:app --bind 0.0.0.0:8000 --workers 1 --threads 4 --timeout 180
```

PowerShell:

```powershell
$env:STEELGUARD_WARM_MODEL="1"
gunicorn app:app --bind 0.0.0.0:8000 --workers 1 --threads 4 --timeout 180
```

Open <http://127.0.0.1:8000/healthz>, then the dashboard. This is the exact
process Render runs, minus the proxy.

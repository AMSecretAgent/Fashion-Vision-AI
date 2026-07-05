# 🚀 Deployment Guide — get a live link in ~5 minutes

Two free options. **Hugging Face Spaces is recommended** — its free CPU tier
has 16 GB RAM, enough for CLIP + BLIP + ResNet together. Streamlit Community
Cloud (~1 GB RAM) also works but only in **lite mode** (BLIP disabled).

---

## Step 0 — Push to GitHub (required for both)

```bash
cd fashionvision-ai

# populate a small gallery first so the deployed demo has similarity search:
#   put 30–200 clothing images into data/database/  (see README §2)
python scripts/build_database.py        # creates data/embeddings.npz + metadata.json

git init
git add .
git commit -m "FashionVision AI — initial release"
git branch -M main
git remote add origin https://github.com/<your-username>/fashionvision-ai.git
git push -u origin main
```

> Commit `data/database/`, `data/embeddings.npz` and `data/metadata.json` —
> the deployed app needs them for the similar-items gallery. Keep the gallery
> ≤ ~200 small images so the repo stays light.

---

## Option A — Hugging Face Spaces (recommended, full app)

1. Create a free account at https://huggingface.co → **New Space**.
2. Space name: `fashionvision-ai` · SDK: **Streamlit** · Hardware: **CPU basic (free)**.
3. Push this repo to the Space (or use "Import from GitHub"):

```bash
git remote add hf https://huggingface.co/spaces/<your-hf-username>/fashionvision-ai
git push hf main
```

4. Add this YAML block to the **top** of `README.md` before pushing to the
   Space (HF requires it):

```yaml
---
title: FashionVision AI
emoji: 👗
colorFrom: purple
colorTo: pink
sdk: streamlit
sdk_version: "1.32.0"
app_file: app.py
pinned: false
---
```

5. The Space builds automatically (first build ~5–10 min: it downloads the
   pretrained weights). Your live link:

```
https://huggingface.co/spaces/<your-hf-username>/fashionvision-ai
```

---

## Option B — Streamlit Community Cloud (lite mode)

1. Go to https://share.streamlit.io → **New app** → pick your GitHub repo,
   branch `main`, main file `app.py`.
2. In **Advanced settings → Secrets/Environment**, add:

```
FASHIONVISION_LITE = "1"
```

   (Disables the 1 GB BLIP model; the description is composed from CLIP
   attributes instead. Everything else — analysis, recommendations,
   similarity search — works normally.)

3. Deploy. Live link format:

```
https://<your-app-name>.streamlit.app
```

---

## Post-deploy checklist

- [ ] Upload a test image → all sections render
- [ ] Similar-items gallery shows results (index committed?)
- [ ] Put the live link + GitHub link at the top of your repo README
- [ ] First request after idle may take ~1–2 min (model loading) — normal

## Troubleshooting

| Symptom | Fix |
|---|---|
| App crashes on startup (Streamlit Cloud) | You forgot `FASHIONVISION_LITE=1` — BLIP doesn't fit in 1 GB |
| "No gallery index found" warning | `data/embeddings.npz` / `metadata.json` not committed; rerun `python scripts/build_database.py` and push |
| HF Space stuck on "Building" | Check the Space's **Logs** tab; usually a missing README YAML header |
| Similar-item images broken | Gallery images under `data/database/` weren't committed |

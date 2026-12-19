# NEUROSCAN AI — Web Experience

A responsive React + TypeScript frontend with a React Three Fiber brain scene, Framer Motion transitions, and a live MRI research workspace.

## Frontend

```bash
cd web
npm install
npm run dev
```

For production, configure `VITE_API_URL` with the public FastAPI service URL (no trailing slash), then build:

```bash
npm run build
```

## Inference API

The API exposes:
- `GET /health` — reports which checkpoints loaded.
- `POST /predict` — classification scores, Grad-CAM overlay, U-Net binary mask and segmentation overlay.

Run locally from the repository root:

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

Model files are deliberately not committed to Git:
- `artifacts/classifier/best.pt`
- `artifacts/segmentation/unet.pt`

Set `NEUROSCAN_CLASSIFIER_MODEL` and `NEUROSCAN_SEGMENTATION_MODEL` to the actual checkpoint paths in the deployment environment. The API starts without checkpoints so its health endpoint can report missing models, but inference stays unavailable until the weights are mounted.

## Deployment

### Frontend — Vercel
1. Import this GitHub repository into Vercel.
2. Set **Root Directory** to `web`.
3. Set environment variable `VITE_API_URL` to the deployed FastAPI URL.
4. Deploy. The included `web/vercel.json` configures the Vite build and SPA fallback.

### API — Render
The repository includes `render.yaml`. It creates a Docker web service and persistent disk mounted at `/var/data/neuroscan`. Upload the two checkpoint files to that mount using your deployment's secure file-transfer method before enabling public inference. Do not commit model weights to the public Git repository. Set `NEUROSCAN_CORS_ORIGINS` to the exact Vercel origin after the frontend URL is known.

## Safety and privacy

Research and education only. Not a medical device; not for diagnosis, screening, triage or treatment decisions. Scores are not calibrated clinical probabilities. Do not upload identifiable patient information.

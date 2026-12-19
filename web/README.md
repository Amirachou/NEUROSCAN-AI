# NEUROSCAN AI — Web Experience

A Vite + React + TypeScript frontend with a React Three Fiber brain scene, Framer Motion transitions and a live classification workspace.

## Run locally

```bash
cd web
npm install
npm run dev
```

## Connect the inference API

Set `VITE_API_URL` to the public base URL of the FastAPI service (no trailing slash), then rebuild:

```env
VITE_API_URL=https://your-api-host.example
```

The UI calls `GET /health` and `POST /predict`. It does not fabricate results: if the API or model checkpoint is unavailable, the workspace explains that the service is not connected.

## Deploy on Vercel

Import this repository into Vercel and set the project Root Directory to `web`. Vercel uses the included `vercel.json` and `npm run build`. Add `VITE_API_URL` in the project environment variables after deploying the FastAPI service separately.

## Medical and privacy notice

Research and education only. Not a medical device; not for diagnosis, screening, triage or treatment decisions. Scores are not calibrated clinical probabilities. Do not upload identifiable patient information.
# FinBase customer support frontend

The frontend is a React and TypeScript chat interface for the FastAPI service. Chat requests are sent from `src/context/ChatContext.tsx`; in development, Vite proxies `/api` to `http://127.0.0.1:8000`.

## Run locally

Start the backend from the `backend` directory:

```powershell
.\venv\Scripts\Activate.ps1
uvicorn app.main:app --reload
```

Then, in a second terminal, start the frontend:

```powershell
cd frontend
npm install
npm run dev
```

Open the local URL printed by Vite. To use a different API base, set `VITE_API_BASE_URL` before building or running Vite. Absolute API URLs may include a trailing `/api`; the client removes that suffix before adding `/chat/ask`. For cross-origin deployments, configure the API server to allow the frontend origin; for same-origin deployments, route `/api` to FastAPI with a reverse proxy.

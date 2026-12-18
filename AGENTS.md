# Repository Guidelines

## Project Structure

AiraLexo Voice AI is an outbound test-call console. The FastAPI backend lives in `backend/app/`. Keep routes in `api/`, call handling and safety checks in `services/`, and provider-specific code in `telephony/`. Backend tests live in `backend/tests/`.

The React and TypeScript frontend lives in `frontend/src/`. Use `components/` for dashboard features, `components/ui/` for shared shadcn/ui primitives, and `lib/api.ts` for API requests and types. Static assets live in `frontend/public/`.

## Build, Test, and Development

Use Python 3.11+ and Node.js 20.19+ on the 20.x line, or Node.js 22.12+. In PowerShell, run commands from the indicated directory.

- In `backend/`, create a virtual environment with `python -m venv .venv` and install `requirements-dev.txt` into it. See `PHASE2.md` for a separate environment and public callback setup.
- In `backend/`, run `.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000` to serve the API and `.\.venv\Scripts\python.exe -m pytest -v` to run the tests.
- In `frontend/`, run `npm ci`, then `npm run dev` to serve the console on port 5173. Vite proxies `/api` to port 8000. Run `npm run lint` for Oxlint and `npm run build` to type-check and bundle the app.

## Coding Style

Use four-space indentation, `snake_case`, and type hints in Python. In TypeScript, use two spaces, single quotes, and omit semicolons. Use PascalCase for React components and camelCase for functions and variables.

## Testing

Name pytest files `test_*.py` and functions `test_*`. Use the FastAPI `TestClient` and `httpx.MockTransport` fixtures in `backend/tests/conftest.py`. The suite blocks real provider HTTP and has no configured coverage threshold. For UI changes, check the affected flow in the browser with live calls disabled.

## Commits and Pull Requests

Use short, imperative commit subjects, such as `Handle duplicate call requests`. In PRs, summarize the change, include verification results, link relevant issues, and attach screenshots for UI changes.

## Configuration and Call Safety

Copy `backend/.env.example` to `backend/.env`. Keep credentials server-side and out of Git. Leave `LIVE_CALLS_ENABLED=false` during routine development. For deliberate live checks, allowlist only E.164 numbers you own or have permission to call. Preserve the duplicate guard and never automatically retry an uncertain call outcome.

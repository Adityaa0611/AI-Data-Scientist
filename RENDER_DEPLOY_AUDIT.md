# Render Deployment Audit — AI-Data-Scientist

**Audit Mode:** Read-Only Discovery (no source files modified, no git commands executed)  
**Repository:** `https://github.com/Adityaa0611/AI-Data-Scientist.git`  
**Branch:** `main` (up to date with `origin/main`)

---

## 1. Architecture & Detected Service Type

- **Framework:** Streamlit (`app.py`)
- **Render Service Type:** **Web Service** (Python 3)
- **Entrypoint:** `app.py`
- **Modules (`agents/`):**
  - `agents/cleaning_agent.py` — `pandas` data cleaning
  - `agents/viz_agent.py` — `matplotlib` + `seaborn` correlation heatmap
  - `agents/ml_agent.py` — `scikit-learn` + `xgboost` model training & leaderboard
  - `agents/reporting_agent.py` — `fpdf` PDF report generation
  - `agents/notebook_agent.py` — `nbformat` Jupyter notebook generation
  - `agents/qa_agent.py` — `langchain_google_genai` (`gemini-2.5-flash`) + `langchain_experimental` pandas DataFrame agent
- **Background Workers / Static Sites / Blueprints:** None detected. No `Procfile`, `render.yaml`, `Dockerfile`, or CI/CD workflows exist.

---

## 2. Build & Start Commands (Render)

> **Blocker:** `requirements.txt` (or `pyproject.toml`) is **missing** from the repository. Render cannot install dependencies until `requirements.txt` is added.

- **Recommended `requirements.txt` packages** (derived from imports):
  - `streamlit`
  - `pandas`
  - `scikit-learn`
  - `xgboost`
  - `matplotlib`
  - `seaborn`
  - `fpdf`
  - `nbformat`
  - `langchain-google-genai`
  - `langchain-experimental`
- **Build Command:**
  ```bash
  pip install -r requirements.txt
  ```
- **Start Command:**
  ```bash
  streamlit run app.py --server.port $PORT --server.address 0.0.0.0
  ```

---

## 3. Environment Variables Checklist

- **Required by Render:**
  - `PORT` — Automatically injected by Render; must be passed to `--server.port $PORT`.
- **Optional / App-Level:**
  - `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) — Currently **not** read from environment variables; `app.py` prompts the user at runtime via `st.text_input(..., type="password")` and passes it to `ChatGoogleGenerativeAI(google_api_key=api_key)`.
- **Hardcoded Secrets:** None found in `app.py` or `agents/*.py`.

---

## 4. Render-Specific Gotchas & Findings

1. **Missing `requirements.txt` (Critical):** Render builds will fail without a dependency manifest.
2. **Missing `.gitignore` (Important):** Untracked `agents/__pycache__/` (`.pyc` files) and `run_history/` (generated `.pdf`, `.csv`, `.ipynb` artifacts) are currently in the working tree and should not be committed.
3. **Ephemeral Filesystem:** `app.py` writes generated reports, cleaned CSVs, and notebooks to `run_history/`. On Render's free/standard tiers, local disk is ephemeral and wiped on every deploy or spin-down. In-session downloads (`st.download_button`) work while the container is alive, but `run_history/` will not persist across restarts unless backed by a Render Persistent Disk or external object storage.
4. **Free-Tier Spin-Down & Session State:** Render free-tier Web Services spin down after 15 minutes of inactivity, which resets Streamlit's `st.session_state`.
5. **Health Check:** Streamlit serves `/` by default (and `/_stcore/health`), which satisfies Render's HTTP health check once bound to `0.0.0.0:$PORT`.
6. **Python Version Pin:** No `runtime.txt` or `.python-version` is present; local `__pycache__` indicates Python 3.13 (`cpython-313.pyc`). Pinning Python (e.g., `PYTHON_VERSION` env var on Render) is recommended for `scikit-learn`/`xgboost` wheel compatibility.

---

## 5. Go / No-Go Push Checklist

- [ ] **No-Go (Current State):** `requirements.txt` and `.gitignore` are missing, and `agents/__pycache__/` + `run_history/` are untracked.
- [ ] Add `.gitignore` (excluding `__pycache__/`, `*.pyc`, `run_history/`, `.env`).
- [ ] Add `requirements.txt` with the detected dependencies.
- [ ] (Optional) Add `render.yaml` Blueprint for one-click Render setup.
- [ ] Verify `git status` shows no secrets, `.pyc` files, or `run_history/` artifacts staged.
- [ ] Commit and push to `https://github.com/Adityaa0611/AI-Data-Scientist.git` (`main`).

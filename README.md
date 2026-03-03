# March Madness Predictor

NCAA champion probability model (Logistic Regression + Elite Efficiency heuristic) with a FastAPI deployment.

## Setup (run in order)

1. **Data**  
   Install deps and scrape data:
   ```bash
   pip install requests pandas
   python get_data.py
   ```
   Produces `ncaa_data.csv` (2015–2025, skip 2020).

2. **Train**  
   Train and save model + scaler:
   ```bash
   pip install scikit-learn joblib
   python train_model.py
   ```
   Produces `march_madness.model` and `scaler.joblib`. Commit these if you deploy.

3. **Run API locally**
   ```bash
   pip install -r requirements.txt
   uvicorn main:app --host 0.0.0.0 --port 10000
   ```
   Requires `march_madness.model` and `scaler.joblib` in the project directory.

## Deploy (Render)

- **Build:** `pip install -r requirements.txt`
- **Start:** `uvicorn main:app --host 0.0.0.0 --port 10000`
- Ensure `march_madness.model` and `scaler.joblib` are in the repo (or built in a prior step). Include `ncaa_data.csv` if you want the web UI team dropdown to be populated.

## Web UI

Run the API and open **http://localhost:10000** in a browser. The page lets you:

- **Pick team** — Choose Team A and Team B from the dataset (from `ncaa_data.csv`).
- **Enter stats** — Or enter AdjOE, AdjDE, AdjEM, EFG_O, EFG_D, WAB, and Season manually.
- **Predict winner** — See head-to-head win probability and champion probability for each team.

## API

- `GET /` — predictor webpage
- `GET /teams` — list of teams with stats (for dropdown)
- `GET /health` — health check
- `POST /predict` — body: `{ "team_a": { "AdjEM", "EFG_O", "EFG_D", "WAB", "AdjOE", "AdjDE", "Season", "name?" }, "team_b": { ... } }`  
  Returns `win_probability` and `champion_probability` for each team.

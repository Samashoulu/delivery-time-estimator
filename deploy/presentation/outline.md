# Delivery Time Estimator -- Presentation Outline

**Total: ~16 slides, 12-15 minutes + 5-minute live demo.** Replace every `<...>` with real numbers before rehearsal.

## Slide 1 -- Title and goal (lead)
- Project name, team names, one sentence: "We predict how many minutes a delivery will take."
- Success metric: **MAE** (primary), RMSE (secondary). Target: a tuned tree model beats the Ridge baseline.

## Slide 2 -- How we worked (lead)
- 13 people, 5 teams, one shared `CONTRACT.md`, one folder per team, PRs merged in order data -> features -> modeling -> deploy.
- Pipeline diagram: `data -> features -> modeling -> deploy`.

## Data team (slides 3-5)
**Slide 3 -- The dataset:** name, source, `<N>` rows, 9 input columns + target.
**Slide 4 -- Cleaning:** mapping to the contract schema, rows removed (missing / impossible / duplicates), `<N>` -> `<N>` rows.
**Slide 5 -- What the data says:** target distribution, time vs distance, time vs traffic (use the EDA charts); 80/20 split with seed 42.

## Features team (slides 6-8)
**Slide 6 -- Raw columns to features:** the 8 engineered features (haversine/manhattan distance, hour, day of week, weekend, rush hour, traffic number, distance x traffic).
**Slide 7 -- Why they help:** pick 3 examples from `features/notes.md` (especially the distance x traffic interaction).
**Slide 8 -- One pipeline:** scaling + one-hot encoding in a single `build_pipeline()`; same code in training and in the app.

## Modeling team (slides 9-11)
**Slide 9 -- Models compared:** Ridge baseline, Random Forest, XGBoost, LightGBM.
**Slide 10 -- Results table:** MAE and RMSE for all 4 models (copy from `metrics.json`); highlight the winner and its gain over Ridge.
**Slide 11 -- Honest evaluation:** tuned with cross-validation on train only; test set used once; limits of the model.

## Deploy team (slides 12-14)
**Slide 12 -- Architecture:** Streamlit UI -> FastAPI `/predict` -> `best_model.joblib` (diagram).
**Slide 13 -- API:** 9-field JSON input, validation (invalid weather -> 422), `/health`, tests.
**Slide 14 -- Demo intro:** what we are about to show.

## Slide 15 -- Live demo (5 minutes, script below)

## Slide 16 -- Conclusions and next steps (lead)
- Result: `<best model>` achieved MAE `<x>` min vs Ridge `<x>` min.
- Next steps: live traffic/weather data, restaurant prep time, retraining schedule, monitoring.
- Questions.

---

# 5-minute live demo script

**Before the demo (do 15 minutes earlier):**
1. `git pull origin main`, activate the venv.
2. Terminal 1: `uvicorn deploy.api:app` -> check the log says `loaded model: best_model` (NOT `dummy_model`).
3. Terminal 2: `streamlit run deploy/app.py`, open the page, run one test prediction.
4. Open `http://localhost:8000/docs` in a second tab.

| Time | Who | What to do / say |
|---|---|---|
| 0:00-0:30 | Presenter | "This is the app our model powers." Show the sidebar: best model and its MAE/RMSE. |
| 0:30-1:30 | Presenter | Short, clear trip: low traffic, clear weather, bike, rating 4.5. Click **Estimate**. Read the ETA. |
| 1:30-2:30 | Presenter | Change **only** traffic to `jam`. Click again. "Same trip, traffic is the only change: the ETA goes up by `<x>` minutes." |
| 2:30-3:30 | Presenter | Make the trip longer (move the dropoff far away) and add `storm`. Show the ETA grows. |
| 3:30-4:15 | Second person | Open `/docs`, send an invalid request (`weather: "sunny"`). Show the clear 422 error: "the API validates input". |
| 4:15-5:00 | Presenter | Wrap up: model -> API -> UI, tests pass, link to the repo. |

**Fallback if the demo fails:**
- Keep a screen recording (`deploy/presentation/demo.mp4`) and 3 screenshots (`demo_1.png`...) of the steps above.
- If the API will not start: say so calmly, switch to the video, continue talking over it.
- If only the UI fails: use `http://localhost:8000/docs` to send the request by hand.
- Common fixes: not in repo root; port 8000 busy (`--port 8001` and change `API_URL` in `deploy/app.py`); venv not activated.

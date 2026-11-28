# Modeling Notes (for slides)

> After running `python modeling/train.py` on the real data, copy the numbers from `modeling/metrics.json` into the table below.

## Results (test set, minutes)
| Model | MAE (primary) | RMSE (secondary) |
|---|---|---|
| ridge (baseline) | <x> | <x> |
| random_forest | <x> | <x> |
| xgboost | <x> | <x> |
| lightgbm | <x> | <x> |

**Winner:** `<best_model>` with MAE `<x>` min -- `<x>` min better than Ridge (`<x>%`).

## How we compared fairly
- Every model is `Pipeline([("prep", build_pipeline()), ("model", estimator)])`, so all models see identical features.
- Tuning: `RandomizedSearchCV`, 5-fold cross-validation on `train.csv` only, scoring = negative MAE, 20 random candidates per model, seed 42.
- `test.csv` was used once, after tuning, for the final scores. The model with the lowest test MAE is saved as `best_model.joblib`.

## Tuning ranges
| Model | Parameter ranges searched |
|---|---|
| ridge | alpha 0.01-100 |
| random_forest | n_estimators 100-400, max_depth {None, 8, 12, 16, 24}, min_samples_leaf 1-9, max_features {sqrt, 0.5, 1.0} |
| xgboost | n_estimators 100-500, max_depth 3-8, learning_rate 0.02-0.30, subsample 0.6-1.0, colsample_bytree 0.6-1.0 |
| lightgbm | n_estimators 100-500, num_leaves 15-79, learning_rate 0.02-0.30, subsample 0.6-1.0, colsample_bytree 0.6-1.0 |

## Why the winner won (fill in)
<1-3 sentences: e.g. trees capture the distance x traffic interaction that Ridge cannot>

## Limits to be honest about
- MAE is an average: some orders will be off by much more (see RMSE).
- The model only knows the 9 input columns; real delays (restaurant prep time, accidents) are invisible to it.

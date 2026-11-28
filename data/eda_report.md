# EDA Report (1 page)

> Fill in the `<...>` parts after running the real dataset through `clean_data.py` and the notebook `data/notebooks/eda.ipynb`. Delete this line when done.

## 1. Dataset source
- **Name / link:** <dataset name and URL>
- **Raw file:** `data/raw/<file>.csv` (<N> rows, <M> columns)
- **Preset used in `clean_data.py`:** `<preset name>`
- **Why we chose it:** <one sentence: has coordinates, timestamp, weather, traffic, vehicle, rating, delivery time>

## 2. Mapping to the contract schema
| Contract column | Raw column | Notes |
|---|---|---|
| `order_id` | <raw> | |
| `order_timestamp` | <raw date + time> | built as `YYYY-MM-DD HH:MM:SS` |
| `pickup_lat` / `pickup_lon` | <raw> | |
| `dropoff_lat` / `dropoff_lon` | <raw> | |
| `weather` | <raw> | <mapping, e.g. sunny -> clear> |
| `traffic_level` | <raw> | <mapping> |
| `vehicle_type` | <raw> | <mapping> |
| `courier_rating` | <raw> | |
| `delivery_time_minutes` | <raw> | <cleaning, e.g. "(min) 24" -> 24> |

**Missing columns / categories (told to the lead on <date>):** <e.g. dataset has no `rain` or `car`>

## 3. Cleaning decisions
| Step | Rows removed |
|---|---|
| Missing or unmapped values | <n> |
| Impossible values (time outside 5-180, rating outside 1-5, bad coordinates) | <n> |
| Duplicates | <n> |
| **Final rows in `cleaned_data.csv`** | **<n> of <N>** |

Split: 80/20, `random_state=42` -> train `<n>` rows, test `<n>` rows. Made once on <date>.

## 4. Top findings
1. **Target:** mean <x> min, median <x> min, range <a>-<b>. <skewed / roughly normal>.
2. **Distance:** correlation with delivery time = <r>. <comment>.
3. **Traffic:** mean time goes from <x> (low) to <y> (jam).
4. **Hour / weather / vehicle:** <strongest pattern you saw>.
5. **Data quality worries for other teams:** <e.g. class imbalance, suspicious coordinates, no weekend orders>.

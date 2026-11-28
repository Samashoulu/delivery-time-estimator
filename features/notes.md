# Feature Notes (for slides)

All features are created by `add_features()` in `features/pipeline.py` and follow `CONTRACT.md` section 4.

| Feature | What it is | Why it helps |
|---|---|---|
| `distance_haversine_km` | Straight-line (great-circle) distance pickup -> dropoff | Distance is the strongest single driver of delivery time |
| `distance_manhattan_km` | `abs(dlat)*111 + abs(dlon)*111*cos(mean_lat)` | City streets are a grid; this is closer to real road distance than a straight line |
| `hour` | Hour of the order (0-23) | Demand and traffic change through the day |
| `day_of_week` | 0=Mon ... 6=Sun | Weekdays and weekends behave differently |
| `is_weekend` | 1 for Sat/Sun | Simple flag so even linear models can use it |
| `is_rush_hour` | 1 if hour in {12, 13, 18, 19, 20} | Lunch and dinner peaks: more orders, slower couriers |
| `traffic_level_num` | low=1, medium=2, high=3, jam=4 | Traffic is ordered, so a number keeps that order |
| `distance_x_traffic` | `distance_haversine_km * traffic_level_num` | Interaction: a long trip hurts much more in a jam than in light traffic |

## Encoding (inside `build_pipeline()`)
- **StandardScaler:** courier_rating, the 3 distance features, traffic_level_num, hour, day_of_week
- **Passthrough:** is_weekend, is_rush_hour (already 0/1)
- **OneHotEncoder (`handle_unknown="ignore"`):** weather, vehicle_type (an unseen category becomes all zeros instead of crashing)
- **Dropped:** raw lat/lon, timestamp, order_id, target

## Why one pipeline?
The pipeline takes the 9 raw columns, so the deploy team never repeats feature code. Training and serving always use identical logic.

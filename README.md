# Gridlock Hackathon 2.0 - Traffic Demand Prediction

---

## Problem Statement

Predict traffic demand at road sensor locations given features like geohash, timestamp, road type, weather, temperature, number of lanes, and vehicle restrictions. The task is a regression problem evaluated using R².

---

## Repository Structure

```
├── feature_engineering.ipynb   # Full pipeline: EDA → feature engineering → extract meaningful information
├── model.ipynb                 # Model training, blending, and submission generation
├── train.csv                   # Training data - Official train data
├── test.csv                    # Test data - Official test data
└── README.md
```

---

## Approach

### Feature Engineering (`feature_engineering.ipynb`)
 
**Step 1 - Understanding Time Patterns**
 
EDA showed a clear demand cycle across the day: demand peaks during the morning and evening rush hours and drops at night. The raw `timestamp` string doesn't expose this to a model, so we extracted `hour` and `minutes`. To avoid the model treating hour 23 and hour 0 as far apart (they aren't), we applied cyclical encodings: `hour_sin`, `hour_cos`, `min_sin`, `min_cos`. We also bucketed hours into named periods (`late_night`, `morning`, `mid_morning`, `afternoon`, `evening`, `night`) since the demand profile showed distinct behaviour at each of these bands.
 
**Step 2 - Extracting Spatial Signal from Geohash**
 
The geohash column encodes location as a hierarchical string: the first few characters represent broader regions, and more characters indicate finer granularity. We observed that demand varies significantly by location, so we decoded the geohash into three spatial levels: `city` (first 3 chars), `district` (4 chars), `neighbourhood` (5 chars). This lets the model learn demand patterns at multiple geographic resolutions. Each level was target-encoded using train-set aggregations (`geo_demand_mean`, `geo_demand_std`, `geo5_demand_mean`) to give the model a direct numeric signal of how busy a location typically is.
 
**Step 3 - Handling Missing Values in RoadType**
 
We found `RoadType` had missing values in the dataset. Before filling, we observed that road type is a fixed physical property of a location - it doesn't change over time. This meant the most reliable fill strategy was spatial: look at the road type of other rows at the same geohash and take the mode. Where that wasn't available, we widened to the neighbourhood (geo5) level, and finally fell back to the global mode. This 3-step cascade respects the spatial structure of the feature rather than just imputing a global average.
 
**Step 4 - Handling Missing Values in Temperature**
 
Temperature had missing entries, too. Unlike road type, temperature does change - but predictably: it follows both location and time of day (mornings are cooler, afternoons warmer). So we computed the median temperature grouped by `(geohash, hour)` from training data and used that as the fill. Any remaining gaps were filled with the global training median.
 
**Step 5 - Handling Missing Values in Weather**
 
Weather followed a similar logic to road type - it tends to be consistent across nearby sensors in the same area. We filled missing `Weather` using the most frequent weather condition at the geohash level, then the neighbourhood level, then the global mode.
 
**Step 6 - Encoding and Interaction Features**
 
With clean features in place, categorical columns were encoded: geohash-derived columns via label encoding, `LargeVehicles` and `Landmarks` as binary flags, and `RoadType`, `Weather`, `time_bucket` via one-hot encoding. We also observed from EDA that large-vehicle permissions and road type both modulate how hour-level demand behaves — highways show different peak patterns than residential streets, and roads with large vehicles exhibit different congestion dynamics. This motivated interaction features: `large_x_lanes`, `large_x_hour`, `large_x_peak` (peak = 9–13), `road_{type}_x_hour`, and `large_x_road_{type}`.
 

### Models

**LightGBM with 5-Fold Cross Validation**
 
We used LightGBM as the primary model, trained with 5-fold KFold CV. Out-of-fold (OOF) predictions were used to validate performance without leakage. Test predictions were averaged across all 5 folds.
 
Key hyperparameters:
| Parameter | Value |
|-----------|-------|
| `n_estimators` | 3000 |
| `learning_rate` | 0.02 |
| `max_depth` | 10 |
| `num_leaves` | 127 |
| `feature_fraction` | 0.8 |
| `bagging_fraction` | 0.8 |
| `reg_alpha / reg_lambda` | 0.1 |
 
Early stopping (patience = 100) was used on each fold's validation set to avoid overfitting.
 
---

## Evaluation Metric

The competition uses a scaled R² score:

```python
score = max(0, 100 * (metrics.r2_score(actual, predicted)))
```

Scores range from 0 to 100, where 100 is a perfect prediction.
This hackathon had a major disadvantage as they used the data from a previous hackathon and only added some columns when shared with us, using row lookup one can easily score a 100 in the leaderboard.

## Results

| Model | Score (Leaderboard) |
|-------|-----------------|
| LightGBM + Ridge Blend | 91.18 |


---

## Team
Chinnari Bhargavi Sai Jyotirmayee

Bishnu Vimal Jha


~ BandB Built for Flipkart × Bengaluru Traffic Police — Gridlock Hackathon 2.0.

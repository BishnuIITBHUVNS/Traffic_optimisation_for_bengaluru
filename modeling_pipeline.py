"""
============================================================
  TRAFFIC DEMAND PREDICTION — FULL MODELING PIPELINE
  Stage 1 : Ridge Regression  (baseline)
  Stage 2 : LightGBM          (main model)
  Stage 3 : Neural Network    (MLP via PyTorch)
  Final   : Weighted blend of LightGBM + NN
============================================================

HOW TO USE
----------
1. Make sure train.csv and test.csv are in the same folder as this file
   (or update the paths at the top of the script).
2. pip install numpy pandas scikit-learn lightgbm torch
3. python modeling_pipeline.py
   → writes  submission.csv  (41778 x 2, columns: Index, demand)
"""

# ── Imports ────────────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
from sklearn.linear_model  import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics       import r2_score
from sklearn.model_selection import KFold
import lightgbm as lgb
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import warnings
warnings.filterwarnings("ignore")

# ── 0.  PATHS ──────────────────────────────────────────────────────────────────
TRAIN_PATH = "train.csv"
TEST_PATH  = "test.csv"
OUT_PATH   = "submission.csv"

# ── 1.  LOAD DATA ──────────────────────────────────────────────────────────────
df_train = pd.read_csv(TRAIN_PATH)
df_test  = pd.read_csv(TEST_PATH)

print(f"Train shape : {df_train.shape}")
print(f"Test  shape : {df_test.shape}")

# ── 2.  COMBINE FOR CONSISTENT FEATURE ENGINEERING ────────────────────────────
# We null-out demand in a copy of train so we can engineer features in one pass.
# The test set never had demand to begin with.
df_test["demand"] = np.nan
df = pd.concat([df_train, df_test], ignore_index=True)

# ── 3.  TIME FEATURES ─────────────────────────────────────────────────────────
"""
WHY: Traffic demand is highly cyclical — rush hour spikes, night valleys.
     Raw hour (0-23) is a bad representation because 23 and 0 are "close"
     in real life but far apart numerically.  sin/cos encoding wraps the
     clock correctly so every model understands proximity.
"""
df["hour"]        = df["timestamp"].str.split(":").str[0].astype(int)
df["minutes"]     = df["timestamp"].str.split(":").str[1].astype(int)
df["time_of_day"] = df["hour"] * 60 + df["minutes"]

df["hour_sin"]  = np.sin(2 * np.pi * df["hour"]        / 24)
df["hour_cos"]  = np.cos(2 * np.pi * df["hour"]        / 24)
df["min_sin"]   = np.sin(2 * np.pi * df["time_of_day"] / (24 * 60))
df["min_cos"]   = np.cos(2 * np.pi * df["time_of_day"] / (24 * 60))

def time_bucket(h):
    if  5 <= h <  9: return "morning"
    if  9 <= h < 12: return "mid_morning"
    if 12 <= h < 15: return "afternoon"
    if 15 <= h < 19: return "evening"
    if 19 <= h < 23: return "night"
    return "late_night"

df["time_bucket"] = df["hour"].apply(time_bucket)

# ── 4.  GEOHASH FEATURES ──────────────────────────────────────────────────────
"""
WHY: A geohash encodes lat/lon into a string where shared prefixes mean
     geographic proximity.  Shorter prefixes = larger area.
     We extract three granularities so the model can see patterns at
     city, district, and neighbourhood scales.
     
     Target encoding (mean/std of demand per location) is one of the
     strongest signals in location-based demand problems.
     We compute these ONLY from df_train to avoid data leakage.
"""
df["city"]         = df["geohash"].str[:3]
df["district"]     = df["geohash"].str[:4]
df["neighbourhood"]= df["geohash"].str[:5]

geo_demand_mean = df_train.groupby("geohash")["demand"].mean().rename("geo_demand_mean")
geo_demand_std  = df_train.groupby("geohash")["demand"].std() .rename("geo_demand_std")
geo5_mean       = (df_train.assign(neighbourhood=df_train["geohash"].str[:5])
                            .groupby("neighbourhood")["demand"].mean()
                            .rename("geo5_demand_mean"))

df = df.merge(geo_demand_mean, on="geohash",      how="left")
df = df.merge(geo_demand_std,  on="geohash",      how="left")
df = df.merge(geo5_mean,       on="neighbourhood", how="left")

global_mean = df_train["demand"].mean()
global_std  = df_train["demand"].std()
df["geo_demand_mean"].fillna(global_mean, inplace=True)
df["geo_demand_std"] .fillna(global_std,  inplace=True)
df["geo5_demand_mean"].fillna(global_mean,inplace=True)

# ── 5.  MISSING VALUE IMPUTATION ──────────────────────────────────────────────
"""
WHY: We always fill from the most specific available level (geohash) and
     fall back to coarser levels, then global.  This preserves local signal
     as much as possible instead of blasting everything with a global median.
"""

# RoadType — categorical → mode imputation
road_mode_geo6 = (df_train.groupby("geohash")["RoadType"]
                           .agg(lambda x: x.mode()[0] if x.notna().any() else np.nan))
road_mode_geo5 = (df_train.groupby(df_train["geohash"].str[:5])["RoadType"]
                           .agg(lambda x: x.mode()[0] if x.notna().any() else np.nan))
df["RoadType"] = df["RoadType"].fillna(df["geohash"].map(road_mode_geo6))
df["RoadType"] = df["RoadType"].fillna(df["neighbourhood"].map(road_mode_geo5))
df["RoadType"] = df["RoadType"].fillna(df_train["RoadType"].mode()[0])

# Temperature — continuous → median by (geohash, hour)
temp_fill = (df_train.assign(hour=df_train["timestamp"].str.split(":").str[0].astype(int))
                     .groupby(["geohash", "hour"])["Temperature"].median())
df["Temperature"] = df["Temperature"].fillna(
    df.apply(lambda r: temp_fill.get((r["geohash"], r["hour"]), np.nan), axis=1))
df["Temperature"] = df["Temperature"].fillna(df_train["Temperature"].median())

# Weather — categorical → mode imputation
weather_mode_geo6 = (df_train.groupby("geohash")["Weather"]
                              .agg(lambda x: x.mode()[0] if x.notna().any() else np.nan))
weather_mode_geo5 = (df_train.groupby(df_train["geohash"].str[:5])["Weather"]
                              .agg(lambda x: x.mode()[0] if x.notna().any() else np.nan))
df["Weather"] = df["Weather"].fillna(df["geohash"].map(weather_mode_geo6))
df["Weather"] = df["Weather"].fillna(df["neighbourhood"].map(weather_mode_geo5))
df["Weather"] = df["Weather"].fillna(df_train["Weather"].mode()[0])

# ── 6.  ENCODING ──────────────────────────────────────────────────────────────
for col in ["district", "neighbourhood", "geohash", "city"]:
    df[col] = df[col].astype("category").cat.codes

df["LargeVehicles"] = (df["LargeVehicles"] == "Allowed").astype(int)
df["Landmarks"]     = (df["Landmarks"]     == "Yes")    .astype(int)

df = pd.get_dummies(df, columns=["RoadType"],    prefix="road",    drop_first=False)
df = pd.get_dummies(df, columns=["Weather"],     prefix="weather", drop_first=False)
df = pd.get_dummies(df, columns=["time_bucket"], prefix="tbucket", drop_first=False)

df.drop(columns=["timestamp"], inplace=True)

# ── 7.  SPLIT BACK INTO TRAIN / TEST ──────────────────────────────────────────
train_clean = df[df["demand"].notna()].copy()
test_clean  = df[df["demand"].isna() ].copy()
test_index  = test_clean["Index"].values

FEATURES = [c for c in df.columns if c not in ["demand", "Index"]]
TARGET   = "demand"

X_train = train_clean[FEATURES].values.astype(np.float32)
y_train = train_clean[TARGET]  .values.astype(np.float32)
X_test  = test_clean [FEATURES].values.astype(np.float32)

print(f"\nFeature count : {len(FEATURES)}")
print(f"X_train shape : {X_train.shape}")
print(f"X_test  shape : {X_test.shape}")

# NaN AUDIT & FIX (train AND test)
# Check both splits - test can have NaNs in columns that were fine in train
# (e.g. a geohash that only appears in test has no target-encoded stats).
# Rule: always compute fill values from train only to avoid leakage.

train_df_check = train_clean[FEATURES]
test_df_check  = test_clean [FEATURES]

nan_in_train = train_df_check.columns[train_df_check.isnull().any()].tolist()
nan_in_test  = test_df_check.columns [test_df_check.isnull().any() ].tolist()
all_nan_cols = list(set(nan_in_train + nan_in_test))

if all_nan_cols:
    print(f"\nWARNING - NaN columns in train : {nan_in_train}")
    print(f"WARNING - NaN columns in test  : {nan_in_test}")
    print("Filling all with train median...")
    for col in all_nan_cols:
        median_val = train_clean[col].median()
        train_clean[col] = train_clean[col].fillna(median_val)
        test_clean[col]  = test_clean[col].fillna(median_val)
    X_train = train_clean[FEATURES].values.astype(np.float32)
    X_test  = test_clean [FEATURES].values.astype(np.float32)
    print("All NaNs fixed.")
else:
    print("\nNo NaNs in train or test feature matrix.")

# ==============================================================================
# STAGE 1 — RIDGE REGRESSION  (baseline)
# ==============================================================================
"""
IDEA
----
Ridge is Ordinary Least Squares with an L2 penalty on the weights.
  loss = ||y - Xw||² + α·||w||²

The penalty stops the model from overfitting by shrinking large weights.
It's fast, interpretable, and gives us a baseline R² to beat.

SCALING is mandatory for Ridge — features with large numeric ranges
(e.g. time_of_day 0-1439) would dominate smaller ones (0/1 flags)
unless we standardise first.
"""
print("\n" + "="*60)
print("STAGE 1 — Ridge Regression")
print("="*60)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

ridge = Ridge(alpha=1.0)
ridge.fit(X_train_s, y_train)

ridge_train_pred = ridge.predict(X_train_s)
ridge_r2 = r2_score(y_train, ridge_train_pred)
print(f"Ridge train R² : {ridge_r2:.4f}")

ridge_test_pred = ridge.predict(X_test_s)

# ==============================================================================
# STAGE 2 — LightGBM  (main model, cross-validated)
# ==============================================================================
"""
IDEA
----
LightGBM is a gradient boosting framework that builds an ensemble of
decision trees, where each tree corrects the residual error of the
previous ones.

Key advantages for this problem:
  - Handles categorical-like integer features (geohash codes) well
  - Automatically captures non-linear interactions (e.g. "rush hour
    only matters on highway roads in hot weather")
  - Fast on large datasets (histogram-based split finding)

We use 5-fold cross-validation to get an honest out-of-fold R² and
average the 5 models' test predictions to reduce variance.
"""
print("\n" + "="*60)
print("STAGE 2 — LightGBM  (5-Fold CV)")
print("="*60)

lgb_params = {
    "objective"        : "regression",
    "metric"           : "rmse",
    "n_estimators"     : 2000,
    "learning_rate"    : 0.05,
    "num_leaves"       : 127,
    "max_depth"        : -1,
    "min_child_samples": 20,
    "feature_fraction" : 0.8,
    "bagging_fraction" : 0.8,
    "bagging_freq"     : 5,
    "reg_alpha"        : 0.1,
    "reg_lambda"       : 0.1,
    "verbose"          : -1,
    "n_jobs"           : -1,
    "random_state"     : 42,
}

kf = KFold(n_splits=5, shuffle=True, random_state=42)
oof_lgb  = np.zeros(len(X_train))
test_lgb = np.zeros(len(X_test))

for fold, (tr_idx, val_idx) in enumerate(kf.split(X_train), 1):
    Xtr, Xval = X_train[tr_idx], X_train[val_idx]
    ytr, yval = y_train[tr_idx], y_train[val_idx]

    model = lgb.LGBMRegressor(**lgb_params)
    model.fit(
        Xtr, ytr,
        eval_set=[(Xval, yval)],
        callbacks=[lgb.early_stopping(100, verbose=False),
                   lgb.log_evaluation(period=200)]
    )
    oof_lgb[val_idx] = model.predict(Xval)
    test_lgb         += model.predict(X_test) / 5

    fold_r2 = r2_score(yval, oof_lgb[val_idx])
    print(f"  Fold {fold}  val R² : {fold_r2:.4f}  |  best iter: {model.best_iteration_}")

lgb_oof_r2 = r2_score(y_train, oof_lgb)
print(f"\nLightGBM OOF R²  : {lgb_oof_r2:.4f}")

# ==============================================================================
# STAGE 3 — NEURAL NETWORK  (MLP via PyTorch)
# ==============================================================================
"""
IDEA
----
A Multi-Layer Perceptron (MLP) learns hierarchical representations of the
input by stacking linear transformations with non-linear activations.

Architecture:
  Input → [512 → BN → ReLU → Dropout(0.3)]
         → [256 → BN → ReLU → Dropout(0.3)]
         → [128 → BN → ReLU → Dropout(0.2)]
         → [64  → BN → ReLU]
         → Output (1 neuron, linear)

Batch Normalisation (BN): normalises layer inputs → faster convergence,
  less sensitive to learning rate.

Dropout: randomly zeros neurons during training → acts as regularisation,
  prevents co-adaptation of neurons (overfitting).

We scale inputs with the same StandardScaler used for Ridge so all
features are on similar scales, which is critical for gradient descent.

We again use 5-fold CV to generate out-of-fold predictions for blending.
"""
print("\n" + "="*60)
print("STAGE 3 — Neural Network  (5-Fold CV)")
print("="*60)

DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
N_FEATURES = X_train_s.shape[1]
EPOCHS     = 80
BATCH_SIZE = 512
LR         = 1e-3

class DemandMLP(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(512, 256),        nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128),        nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 64),         nn.BatchNorm1d(64),  nn.ReLU(),
            nn.Linear(64, 1)
        )
    def forward(self, x):
        return self.net(x).squeeze(1)


oof_nn  = np.zeros(len(X_train_s))
test_nn = np.zeros(len(X_test_s))

for fold, (tr_idx, val_idx) in enumerate(kf.split(X_train_s), 1):
    Xtr  = torch.tensor(X_train_s[tr_idx], dtype=torch.float32)
    Xval = torch.tensor(X_train_s[val_idx], dtype=torch.float32)
    ytr  = torch.tensor(y_train[tr_idx],    dtype=torch.float32)
    yval_np = y_train[val_idx]

    train_ds = TensorDataset(Xtr, ytr)
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)

    net       = DemandMLP(N_FEATURES).to(DEVICE)
    optimizer = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.MSELoss()

    best_val_r2   = -np.inf
    best_val_pred = None
    best_test_pred= None

    for epoch in range(1, EPOCHS + 1):
        net.train()
        for xb, yb in train_dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(net(xb), yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

        net.eval()
        with torch.no_grad():
            val_pred  = net(Xval.to(DEVICE)).cpu().numpy()
            test_pred = net(torch.tensor(X_test_s, dtype=torch.float32).to(DEVICE)).cpu().numpy()
        val_r2 = r2_score(yval_np, val_pred)

        if val_r2 > best_val_r2:
            best_val_r2    = val_r2
            best_val_pred  = val_pred.copy()
            best_test_pred = test_pred.copy()

    oof_nn[val_idx]  = best_val_pred
    test_nn          += best_test_pred / 5

    print(f"  Fold {fold}  best val R² : {best_val_r2:.4f}")

nn_oof_r2 = r2_score(y_train, oof_nn)
print(f"\nNeural Net OOF R²  : {nn_oof_r2:.4f}")

# ==============================================================================
# FINAL — WEIGHTED BLEND
# ==============================================================================
"""
IDEA
----
Blending combines model predictions by weighted average.
Models trained with different inductive biases (trees vs. neural nets)
tend to make different types of errors, so blending reduces overall error.

We search for the optimal weight w in [0, 1] on the OOF predictions
(no data leakage — these are out-of-fold, never seen during training).
  blend_oof = w * lgb_oof + (1-w) * nn_oof
We pick w that maximises OOF R² and apply the same weight to the test set.
"""
print("\n" + "="*60)
print("FINAL — Weighted Blend")
print("="*60)

best_w, best_blend_r2 = 0.5, -np.inf
for w in np.linspace(0, 1, 101):
    blend = w * oof_lgb + (1 - w) * oof_nn
    r2 = r2_score(y_train, blend)
    if r2 > best_blend_r2:
        best_blend_r2 = r2
        best_w = w

print(f"Optimal LGB weight : {best_w:.2f}  |  NN weight : {1-best_w:.2f}")
print(f"Blend OOF R²       : {best_blend_r2:.4f}")

final_pred = best_w * test_lgb + (1 - best_w) * test_nn

# ── 8.  SAVE SUBMISSION ───────────────────────────────────────────────────────
submission = pd.DataFrame({"Index": test_index, "demand": final_pred})
submission.to_csv(OUT_PATH, index=False)
print(f"\n✅  Submission saved to '{OUT_PATH}'  —  shape: {submission.shape}")
print(submission.head())

# ── 9.  SUMMARY TABLE ─────────────────────────────────────────────────────────
print("\n" + "="*60)
print("MODEL PERFORMANCE SUMMARY")
print("="*60)
print(f"{'Model':<25} {'Train/OOF R²':>12}")
print("-"*40)
print(f"{'Ridge Regression':<25} {ridge_r2:>12.4f}  ← train R² (optimistic)")
print(f"{'LightGBM (OOF)':<25} {lgb_oof_r2:>12.4f}  ← honest CV score")
print(f"{'Neural Network (OOF)':<25} {nn_oof_r2:>12.4f}  ← honest CV score")
print(f"{'Blend (OOF)':<25} {best_blend_r2:>12.4f}  ← final honest score")
print("="*60)
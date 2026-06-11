# Ames Housing Price Prediction

Kaggle competition — predicting house sale prices from the Ames, Iowa housing dataset.

**Public score: 0.11659 RMSE**

---

## Project structure

```
├── Data/
│   ├── train.csv
│   └── test.csv
├── EDA.ipynb
├── housing_prediction_model.ipynb
└── submission1.csv
```

---

## Approach

### 1. Exploratory Data Analysis (`EDA.ipynb`)
- Missing value analysis across all columns
- Distribution plots for numeric features
- Target variable analysis (`SalePrice`)
- Correlation heatmap
- Category-level mean price comparisons for categorical features

### 2. Preprocessing (`HousingImputer`)
Custom sklearn transformer that handles imputation without data leakage — all statistics are learned from training data only and applied to test data.

**Dropped columns** (>93% missing, near-zero signal):
- `PoolQC`, `MiscFeature`, `Alley`

**Domain-aware imputation:**
- Basement columns — distinguished between "no basement" (fill `No`) and genuine data entry errors (mode impute)
- `MasVnrType` / `MasVnrArea` — handled three separate cases based on which combination was missing
- `LotFrontage` — filled with neighborhood median rather than global median
- `GarageYrBlt` — engineered into `GarageAge = YrSold - GarageYrBlt`, then dropped
- Remaining categoricals — filled with `No` (absence, not missing)
- Remaining numerics — filled with median as safety net

### 3. Feature Engineering (`HousingFeatureEngineer`)
Custom sklearn transformer — stateless, no leakage risk.

**Combination features:**
- `TotalSF` = 1st floor + 2nd floor + basement SF
- `TotalBath` = full baths + basement full baths + 0.5 × half baths
- `TotalPorch` = sum of all porch area columns
- `BsmtFinRatio` = finished basement SF / total basement SF

**Age features:**
- `HouseAge` = year sold − year built
- `RemodAge` = year sold − year remodeled
- `WasRemodeled` = binary flag

**Boolean flags:**
- `HasFireplace`, `HasGarage`, `HasBasement`, `Has2ndFloor`, `HasPorch`

**Interaction features:**
- `QualxSF` = `OverallQual` × `GrLivArea`
- `GarageScore` = `GarageCars` × `GarageArea`

**Log transforms** applied to skewed columns (skewness > 0.75):
`LotArea`, `MasVnrArea`, `LotFrontage`, `BsmtFinSF1`, `BsmtFinSF2`, `BsmtUnfSF`, `WoodDeckSF`, `MiscVal`, `TotalSF`, `TotalPorch`, `GrLivArea`, `QualxSF`, `GarageScore`

**Dropped redundant columns** after combination:
`FullBath`, `HalfBath`, `BsmtFullBath`, `BsmtHalfBath`, `OpenPorchSF`, `EnclosedPorch`, `3SsnPorch`, `ScreenPorch`, `YearBuilt`, `YearRemodAdd`

### 4. Encoding (`ColumnTransformer`)

- **Ordinal encoding** — quality/condition columns with natural order (`Po < Fa < TA < Gd < Ex`)
- **One-hot encoding** — nominal categorical columns
- **StandardScaler** — all numeric columns (required for ElasticNet)

### 5. Modeling

Target variable log-transformed (`np.log1p`) before training, inverse-transformed (`np.expm1`) after prediction.

Each model wrapped in a full pipeline (imputer → feature engineer → encoder → model) to prevent leakage during cross-validation.

**Models evaluated (5-fold CV RMSE):**

| Model | CV RMSE | Test RMSE |
|---|---|---|
| ElasticNet | 0.1292 | 0.1305 |
| XGBoost | 0.1208 | 0.1334 |
| Random Forest | 0.1395 | 0.1452 |

**Hyperparameter tuning:**
- ElasticNet — `GridSearchCV` over `alpha` and `l1_ratio`
- XGBoost — `RandomizedSearchCV` over `n_estimators`, `learning_rate`, `max_depth`, `subsample`, `colsample_bytree`
- Random Forest — `GridSearchCV` over `n_estimators`, `max_depth`, `min_samples_split`

**Final model — Stacking ensemble:**
- Base models: ElasticNet + XGBoost + Random Forest
- Meta model: Ridge regression
- Trained on full training data before submission

---

## Results

```
Public leaderboard RMSE: 0.11659
```

Predicted sale price range: $43,909 — $514,820 (mean $177,837)

---

## Requirements

```
pandas
numpy
scikit-learn
xgboost
matplotlib
seaborn
scipy
```

---

## Usage

```python
# train
stacking.fit(X, y)

# predict
y_pred = np.expm1(stacking.predict(test_X))
```

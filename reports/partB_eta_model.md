# Part B Stage 1: Delivery-Time (ETA) Regression Model

<!-- STAGE1_TASK1_START -->
## Stage 1 Task 1: problem framing

Business brief: show customers a delivery-time estimate they can trust.

| Item | Decision |
|---|---|
| Target | `delivery_time_min` |
| Problem type | Supervised regression |
| Success metric | Root mean squared error (RMSE), measured in minutes |
| Training data | `data/train.csv` |
| Test data | `data/test.csv` |
| Baseline | Predict the training-set mean delivery time for every order in the test set |

The baseline mean was calculated only from `data/train.csv` and is 53.913148 minutes. Applying that same constant prediction to all 2392 rows of `data/test.csv` gives a baseline test RMSE of 14.475624 minutes.

The test target is used only to calculate this already-chosen baseline's RMSE. It is not used to choose, tune or alter the baseline.

### Success criterion

The final model must reduce test RMSE by at least 30 percent relative to the baseline. Equivalently, final test RMSE must be at most 10.132937 minutes, a reduction of at least 4.342687 minutes from the baseline.

### Reporting-only rule for test RMSE

The baseline test RMSE and every later test RMSE are reporting figures only. The test set must not be used for model selection, tuning, feature selection, early stopping or any other decision. All such decisions must use only training/validation data, and test figures are reported after decisions are made.
<!-- STAGE1_TASK1_END -->

<!-- STAGE1_TASK2_START -->
## Stage 1 Task 2: feature engineering and leakage register

Only `data/train.csv` was used to fit preprocessing and to run these checks (9568 rows). Test data was not used for feature selection or fitting.

### Engineered features

| Feature group | Created features | Purpose |
|---|---|---|
| Restaurant join | cuisine, rating, avg_prep_min, price_tier | Static restaurant attributes joined from restaurants.csv. |
| Time | hour, hour_sin, hour_cos, peak_hour | Captures time-of-day and peak 19-21 window. |
| Frequency | restaurant_freq | Training-order count for the restaurant; unseen IDs get 0. |
| Interactions | distance_rain, distance_heavy_rain | Distance effect under rain and heavy rain. |
| Binned | distance_bin | Distance bands 0-5, 5-10, 10-15 and 15+ km. |
| Order features | items, order_value_inr, distance_km, city, weather, payment_mode, promo_used | Known quote-time order inputs. |

### Restaurant frequency encoding

The dictionary was computed once from the full training set with `train["restaurant_id"].value_counts().to_dict()`. It uses no target variable, so computing it once on all training rows is acceptable and avoids leakage. `build_features` maps each incoming restaurant ID through this dictionary and assigns 0 to an unseen ID. The dictionary is passed into the pipeline as `FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})`, so it travels inside any pickled pipeline and is never recomputed from new data.

### Preprocessing design

Every pipeline begins with the feature-engineering FunctionTransformer, followed by a ColumnTransformer. Numeric columns use median imputation and standard scaling. Categorical columns use constant-value imputation and one-hot encoding with `handle_unknown="ignore"`. Linear-family models use `drop="first"`; tree-based models keep full one-hot encoding. All statistics were fitted on training data only.

### Linear design-matrix rank verification

Dense transformed training matrix shape: (9568, 33). Calculated rank with intercept: 34. `X.shape[1] + 1`: 34. Full column rank confirmed: True.

### Verification checks

| Check | Result |
|---|---|
| build_features ran on training data | True |
| Restaurant join kept row count | True |
| Hour values correct | True |
| Peak-hour flag correct | True |
| Sine/cosine correct | True |
| Unseen restaurant frequency is 0 | True |
| Interaction features exist | True |
| Binned feature exists | True |
| No target/leakage columns in features | True |
| Feature column list is explicit | True |
| features_step_is_first | True |
| function_transformer_keeps_freq_counts | True |
| pickle_round_trip_keeps_freq_counts | True |
| linear_onehot_drop_first | True |
| tree_onehot_keeps_full_encoding | True |
| unknown_categories_ignored | True |
| full_rank_design | True |

Hour range observed: 10 to 23. Peak-hour rows: 3827. Sine maximum difference: 0.000000000000. Cosine maximum difference: 0.000000000000. Unseen restaurant frequency: 0.0. Leaked feature columns: [].

### Complete leakage register for orders.csv

| orders.csv column | Decision | Known at estimate time? | Reason |
|---|---|---|---|
| order_id | Excluded | Known | Identifier only; no stable predictive meaning. |
| customer_id | Excluded | Known | Raw identifier; excluded to avoid memorising customers. |
| restaurant_id | Excluded as raw ID | Known | Replaced by training-derived restaurant_freq; raw ID is arbitrary. |
| order_ts | Excluded as raw text | Known | Hour, hour_sin, hour_cos and peak_hour are extracted from it. |
| city | Kept | Known | Customer city is available when the estimate is shown. |
| items | Kept | Known | Basket size is known at order placement. |
| order_value_inr | Kept | Known | Basket value is known at order placement. |
| distance_km | Kept | Known | Delivery distance is known when the estimate is shown. |
| prep_time_min | Excluded | Not reliably known | This is the realised order-specific preparation time, not a quote-time input. Restaurant-level avg_prep_min from restaurants.csv is kept instead. |
| rider_load | Excluded | Not reliably known | This reflects the eventual assigned rider's load after dispatch, so it is not safely available at quote time. |
| weather | Kept | Known | Current/forecast weather is available at quote time. |
| payment_mode | Kept | Known | Chosen payment mode is known at order placement. |
| promo_used | Kept | Known | Promotion use is known at order placement. |
| delivery_time_min | Excluded | Not known | This is the regression target. |
| cancelled | Excluded | Not known | Future outcome after the estimate is shown. |
| refund_issued | Excluded | Not known | Future outcome and explicit leakage risk. |

`prep_time_min` is excluded because the recorded value is the realised order-specific preparation time, not reliably known when the estimate is shown; the joined restaurant-level `avg_prep_min` is kept instead. `rider_load` is excluded because it reflects the eventual assigned rider's load after dispatch. The Part E serving feature list must use exactly the retained engineered columns above and must not request `prep_time_min` or `rider_load`.

`is_value_outlier` is not an `orders.csv` column; it is a Part A audit flag and is also excluded from the model features.
<!-- STAGE2_TASK10_LEAKAGE_ADDENDUM_START -->
### Stage 2 Task 10 leakage-register update

The following rows are added to the leakage register for the cancellation-risk tasks. They clarify the availability decision for two downstream outcomes and do not reverse the existing decisions for `prep_time_min` or `rider_load` recorded above.

| Column | Decision | Reason |
|---|---|---|
| refund_issued | Excluded | Downstream outcome information unavailable at order time |
| delivery_time_min | Excluded | Actual delivery duration is only known after delivery |

`prep_time_min` remains **Excluded** with availability decision **Not reliably known**: This is the realised order-specific preparation time, not a quote-time input. Restaurant-level avg_prep_min from restaurants.csv is kept instead.

`rider_load` remains **Excluded** with availability decision **Not reliably known**: This reflects the eventual assigned rider's load after dispatch, so it is not safely available at quote time.
<!-- STAGE2_TASK10_LEAKAGE_ADDENDUM_END -->
<!-- STAGE1_TASK2_END -->

<!-- STAGE1_TASK3_START -->
## Stage 1 Task 3: linear and distance-based models

All fitting, cross-validation, coefficients and model selection use only `data/train.csv` (9568 rows). No test data was read, so test information could not influence the model or k choice.

### Linear Regression methodology

The model uses the Task 2 `FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})` as its first step, followed by the Task 2 preprocessing ColumnTransformer and `LinearRegression()`. The design was fitted on all training rows for the reported coefficients. For a like-for-like comparison with KNN, the same complete pipeline was also evaluated with the same 5-fold shuffled cross-validation protocol (seed 42) using RMSE. Task 2 already verified that this linear design matrix plus intercept has full column rank (34).

### Linear Regression results

Mean 5-fold CV RMSE: 6.020976 minutes. Training fit RMSE on the 9568 rows used for coefficient estimation: 5.987379 minutes. Both figures use training data only.

### Three largest coefficients by absolute value

| Rank | Feature | Coefficient | Absolute coefficient | Type | Baseline category | Interpretation in delivery-time minutes |
|---|---|---|---|---|---|---|
| 1 | `weather_heavy_rain` | 14.026259 | 14.026259 | one-hot dummy | clear | Being `heavy_rain` rather than baseline `clear` for `weather` changes the predicted delivery time by 14.026259 minutes, holding other features fixed. |
| 2 | `distance_km` | 11.616900 | 11.616900 | standardised numeric | Not applicable | A one-standard-deviation increase in `distance_km` (1 SD = 2.788221 units) changes the predicted delivery time by 11.616900 minutes, holding other features fixed. |
| 3 | `weather_rain` | 5.470494 | 5.470494 | one-hot dummy | clear | Being `rain` rather than baseline `clear` for `weather` changes the predicted delivery time by 5.470494 minutes, holding other features fixed. |

Numeric predictors were standardised by the pipeline, so their coefficients describe the change in predicted minutes per one standard deviation increase, holding other features fixed. For every one-hot dummy, the coefficient is a difference from the explicitly named baseline category, not an absolute effect for that category.

### KNN methodology

KNN regression used the complete Task 2 pipeline so feature engineering, imputation, numeric standardisation and one-hot encoding were fitted inside each of the five cross-validation training folds. Numeric features were standardised; categorical features were one-hot encoded without dropping a baseline so no arbitrary category gets privileged zero-distance status under Euclidean distance. Every odd k from 3 to 31 inclusive was evaluated with `KFold(n_splits=5, shuffle=True, random_state=42)`. The scorer returned negative RMSE and the reported value is its negated mean, i.e. mean RMSE in minutes.

### k versus mean CV RMSE

| k | Mean CV RMSE (minutes) |
|---|---|
| 3 | 8.432602 |
| 5 | 7.980471 |
| 7 | 7.814348 |
| 9 | 7.748931 |
| 11 | 7.704713 |
| 13 | 7.676890 |
| 15 | 7.664662 |
| 17 | 7.667809 |
| 19 | 7.682143 |
| 21 | 7.689551 |
| 23 | 7.707419 |
| 25 | 7.720692 |
| 27 | 7.736426 |
| 29 | 7.753971 |
| 31 | 7.768807 |

Best k by cross-validation only: **15**, with mean CV RMSE **7.664662 minutes**. The test set was not used to choose k.

### Linear Regression vs KNN

Using the same 5-fold protocol on `data/train.csv`, Linear Regression achieved a mean CV RMSE of 6.020976 minutes and the best KNN (k=15) achieved 7.664662 minutes. Linear Regression has the lower cross-validated RMSE by 1.643686 minutes (lower is better). Linear Regression is simpler and directly interpretable through coefficients; KNN can capture local structure but is more sensitive to feature scaling and distance behaviour. No test-set figure was used for this comparison.

### Task 3 verification

| Check | Result |
|---|---|
| Linear Regression fitted successfully | True |
| Linear coefficient count | 33 (expected 33) |
| KNN k values tested | 15 values: 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31 |
| Folds used per k | [5] |
| KFold n_splits | 5 |
| KFold shuffle | True |
| KFold random_state | 42 |
| Complete pipeline fitted inside each fold | True |
| Best k chosen only from CV RMSE | True |
| Script reads no test data | True |
<!-- STAGE1_TASK3_END -->

<!-- STAGE1_TASK4_START -->
## Stage 1 Task 4: regularisation

All tuning uses only `data/train.csv` (9568 rows) with the same 5-fold shuffled `KFold(n_splits=5, shuffle=True, random_state=42)` protocol as Task 3. Test data was never read for tuning or model selection.

### Methodology

Each model reuses the Task 2 feature-engineering FunctionTransformer and linear-family preprocessing (`drop="first"`, `handle_unknown="ignore"`, median imputation and standard scaling). For every penalty value, a fresh clone of the complete pipeline was fitted inside each of the five training folds and RMSE was measured on that fold's held-out training rows. The penalty with the lowest mean CV RMSE was selected, then the selected pipeline was refitted on all 9568 training rows. ElasticNet's `l1_ratio` was fixed at 0.5; its tuned penalty was `alpha`.

### Penalty grid

Logarithmic grid of 9 values: 1.000000e-04, 5.623413e-04, 3.162278e-03, 1.778279e-02, 1.000000e-01, 5.623413e-01, 3.162278e+00, 1.778279e+01, 1.000000e+02.

### Cross-validation results

| Model | Alpha | Mean CV RMSE | Std CV RMSE |
|---|---|---|---|
| Ridge | 1.000000e-04 | 6.020976 | 0.178109 |
| Ridge | 5.623413e-04 | 6.020976 | 0.178109 |
| Ridge | 3.162278e-03 | 6.020976 | 0.178110 |
| Ridge | 1.778279e-02 | 6.020972 | 0.178114 |
| Ridge | 1.000000e-01 | 6.020953 | 0.178138 |
| Ridge | 5.623413e-01 | 6.020853 | 0.178271 |
| Ridge | 3.162278e+00 | 6.020556 | 0.179020 |
| Ridge | 1.778279e+01 | 6.023629 | 0.183095 |
| Ridge | 1.000000e+02 | 6.080939 | 0.199226 |
| Lasso | 1.000000e-04 | 6.020867 | 0.178155 |
| Lasso | 5.623413e-04 | 6.020406 | 0.178351 |
| Lasso | 3.162278e-03 | 6.018992 | 0.179339 |
| Lasso | 1.778279e-02 | 6.019512 | 0.184853 |
| Lasso | 1.000000e-01 | 6.074708 | 0.199782 |
| Lasso | 5.623413e-01 | 6.579637 | 0.209012 |
| Lasso | 3.162278e+00 | 8.875902 | 0.148563 |
| Lasso | 1.778279e+01 | 14.625343 | 0.192499 |
| Lasso | 1.000000e+02 | 14.625343 | 0.192499 |
| ElasticNet | 1.000000e-04 | 6.020837 | 0.178242 |
| ElasticNet | 5.623413e-04 | 6.020372 | 0.178857 |
| ElasticNet | 3.162278e-03 | 6.021234 | 0.182046 |
| ElasticNet | 1.778279e-02 | 6.060651 | 0.196873 |
| ElasticNet | 1.000000e-01 | 6.293999 | 0.219215 |
| ElasticNet | 5.623413e-01 | 7.107986 | 0.186946 |
| ElasticNet | 3.162278e+00 | 10.897340 | 0.145424 |
| ElasticNet | 1.778279e+01 | 14.418584 | 0.193616 |
| ElasticNet | 1.000000e+02 | 14.625343 | 0.192499 |

### Selected penalty strengths

| Model | Selected alpha | Mean CV RMSE | Std CV RMSE | Full-train fit RMSE | Exact-zero coefficients |
|---|---|---|---|---|---|
| Ridge | 3.162278e+00 | 6.020556 | 0.179020 | 5.987545 | 0 |
| Lasso | 3.162278e-03 | 6.018992 | 0.179339 | 5.988193 | 3 |
| ElasticNet | 5.623413e-04 | 6.020372 | 0.178857 | 5.987549 | 1 |

### Lasso zero coefficients

For the selected Lasso alpha 3.162278e-03, exactly 3 of the 33 coefficients are zero.

| Feature | Coefficient | Baseline category | Meaning |
|---|---|---|---|
| distance_heavy_rain | 0.000000 | Not applicable | No estimated effect after regularisation. |
| cuisine_Chinese | 0.000000 | Biryani | No estimated difference for `Chinese` versus baseline `Biryani` in `cuisine`. |
| distance_bin_10-15 | 0.000000 | 0-5 | No estimated difference for `10-15` versus baseline `0-5` in `distance_bin`. |

A zeroed one-hot dummy means there is no estimated difference from its named baseline category after regularisation; it does not mean the baseline itself has an absolute zero effect.

### L1 versus L2 regularisation

Ridge adds an L2 penalty proportional to the sum of squared coefficients. Its objective is smooth, so it generally shrinks coefficients toward zero but does not set them exactly to zero. Lasso adds an L1 penalty proportional to the sum of absolute coefficients; the diamond-shaped constraint region has corners on the coordinate axes, so optimum solutions often land on a corner and produce exact zeros. ElasticNet combines L1 and L2 penalties, allowing sparse solutions while retaining some Ridge-like shrinkage and grouping of correlated predictors.

### Ridge, Lasso and ElasticNet comparison

On the same training-only 5-fold protocol, Ridge: mean CV RMSE 6.020556 minutes, selected alpha 3.162278e+00, 0 exact-zero coefficients; Lasso: mean CV RMSE 6.018992 minutes, selected alpha 3.162278e-03, 3 exact-zero coefficients; ElasticNet: mean CV RMSE 6.020372 minutes, selected alpha 5.623413e-04, 1 exact-zero coefficients. Best mean CV RMSE: Lasso at 6.018992 minutes. Ridge generally shrinks coefficients without zeroing them; Lasso performs feature selection; ElasticNet combines both behaviours. No test-set result was used in this comparison.

### Task 4 verification

| Check | Result |
|---|---|
| Penalty values evaluated | 9 |
| Grid is logarithmic and evenly spaced | True |
| CV folds | 5 |
| CV shuffle | True |
| CV random_state | 42 |
| All three models completed CV | True |
| Complete pipeline refitted per fold | True |
| Selected penalties chosen only from training CV | True |
| Lasso zeros from actual fitted model | True |
<!-- STAGE1_TASK4_END -->

<!-- STAGE1_TASK5_START -->
## Stage 1 Task 5: tree ensembles

Only `data/train.csv` was read. The Part A test set was not used for fitting, early stopping, feature importance or any decision.

### ETA validation split

The split is defined once in `src/features.py` and reused by both models and both importance methods:

`train_test_split(train, test_size=0.2, random_state=42)`

From 9568 rows this gives 7654 ETA-training rows and 1914 ETA-validation rows. Both Random Forest validation scoring and XGBoost early stopping use this exact validation set; no separate split was created.

### Random Forest configuration and results

Pipeline: Task 2 `build_features` FunctionTransformer plus full one-hot tree preprocessing plus `RandomForestRegressor` with n_estimators=200, oob_score=True and random_state=42.

OOB R-squared: **0.802273**. ETA-validation R-squared: **0.818796**. ETA-validation RMSE: 6.188693 minutes.

OOB R-squared is 0.802273 and validation R-squared is 0.818796; the validation minus OOB gap is 0.016523. The two estimates are closely aligned, suggesting OOB is a reliable internal check.

### XGBoost configuration and results

XGBoost 3.4.1 `XGBRegressor` was fitted on the same 80 percent ETA-training portion after the same Task 2 tree preprocessing was fitted on that portion. It used n_estimators=1000, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8, objective=reg:squarederror, eval_metric=rmse, random_state=42, and early_stopping_rounds=30 passed only to this direct fit with the ETA-validation set as eval_set.

Best iteration: **148**. Best eval RMSE at that iteration: 5.988879. Validation R-squared: 0.830308; validation RMSE: 5.988879 minutes.

No `early_stopping_rounds` was used inside `cross_validate`, `GridSearchCV` or `RandomizedSearchCV`; no test data was used for early stopping.

### Random Forest feature importance: impurity-based

| Rank | Feature | Impurity importance |
|---|---|---|
| 1 | distance_km | 0.637856 |
| 2 | avg_prep_min | 0.131082 |
| 3 | weather_clear | 0.043310 |
| 4 | peak_hour | 0.022859 |
| 5 | order_value_inr | 0.021723 |

### Random Forest feature importance: permutation

Permutation importance used the ETA-validation split transformed through the fitted pipeline, 10 repeats and random_state=42, with R-squared as the scoring function.

| Rank | Feature | Mean importance | Std importance |
|---|---|---|---|
| 1 | distance_km | 1.166102 | 0.032952 |
| 2 | avg_prep_min | 0.207954 | 0.005567 |
| 3 | weather_clear | 0.059974 | 0.003787 |
| 4 | peak_hour | 0.045325 | 0.002878 |
| 5 | distance_heavy_rain | 0.022112 | 0.001227 |

Impurity importance measures training-set variance reduction and can favour continuous or high-cardinality features. Permutation importance measures the validation R-squared drop when one feature is shuffled, so correlated features can appear less important because another feature substitutes for them. That is why the two rankings may disagree.

### Task 5 verification

| Check | Result |
|---|---|
| Single ETA split helper | True |
| No extra split call in Task 5 script | True |
| Split is 80/20 | True |
| Random Forest oob_score enabled | True |
| OOB R-squared computed from fitted model | True |
| Validation R-squared uses same val rows | True |
| XGBoost early stopping uses same val rows | True |
| No CV/search estimator call used | True |
| early_stopping_rounds only on direct XGB fit | True |
| Impurity ranking has 5 features | True |
| Permutation ranking has 5 features | True |
| No test data read | True |
<!-- STAGE1_TASK5_END -->
<!-- STAGE1_TASK6_START -->
## Stage 1 Task 6: validation protocol, tuning and experiment tracking

### Validation protocol

All feature, hyperparameter, model and selection decisions used only `data/train.csv` (9568 rows). The single ETA split from Task 5 was reused unchanged via `make_eta_validation_split(train)`: 7654 rows for the fit and 1914 rows for validation. Hyperparameter selection used 5-fold shuffled `KFold(n_splits=5, shuffle=True, random_state=42)` on the full training set. The Part A test set was read once, after selection, only to calculate the FINAL row below.

Both searches used the existing Task 2 pipeline with `build_features` as the first `FunctionTransformer` step. Imputation, scaling and one-hot encoding stayed inside that pipeline, so those statistics were refitted inside each CV fold. The fixed Task 2 training-derived restaurant-frequency map was passed through the same `FunctionTransformer` as in Tasks 1–5. RMSE was the selection metric; the custom scorer returned negative RMSE and all tables below show positive RMSE in minutes.

### GridSearchCV: exhaustive Ridge grid

Exhaustive grid over one parameter with 12 logarithmically spaced alpha values: 1.000000e-04, 3.511192e-04, 1.232847e-03, 4.328761e-03, 1.519911e-02, 5.336699e-02, 1.873817e-01, 6.579332e-01, 2.310130e+00, 8.111308e+00, 2.848036e+01, 1.000000e+02. Every one of the 12 combinations was evaluated with the same 5-fold CV. `refit=False` was used so no configuration was fitted on the full training set before selection.

| Run | Alpha | Mean CV RMSE | Std CV RMSE | ETA val RMSE |
|---|---|---|---|---|
| GRID_01 | 1.000000e-04 | 6.020976 | 0.178109 | 5.875109 |
| GRID_02 | 3.511192e-04 | 6.020976 | 0.178109 | 5.875109 |
| GRID_03 | 1.232847e-03 | 6.020976 | 0.178109 | 5.875108 |
| GRID_04 | 4.328761e-03 | 6.020975 | 0.178110 | 5.875107 |
| GRID_05 | 1.519911e-02 | 6.020973 | 0.178113 | 5.875102 |
| GRID_06 | 5.336699e-02 | 6.020964 | 0.178124 | 5.875086 |
| GRID_07 | 1.873817e-01 | 6.020933 | 0.178163 | 5.875028 |
| GRID_08 | 6.579332e-01 | 6.020834 | 0.178299 | 5.874836 |
| GRID_09 | 2.310130e+00 | 6.020609 | 0.178775 | 5.874259 |
| GRID_10 | 8.111308e+00 | 6.020888 | 0.180433 | 5.873171 |
| GRID_11 | 2.848036e+01 | 6.028673 | 0.185849 | 5.876633 |
| GRID_12 | 1.000000e+02 | 6.080939 | 0.199226 | 5.923498 |

Lowest Ridge CV RMSE: GRID_09 with alpha 2.310130e+00 at 6.020609 minutes; its ETA validation RMSE was 5.874259 minutes.

### RandomizedSearchCV: XGBoost configurations

`RandomizedSearchCV` sampled 20 configurations with `random_state=42` from distributions over `n_estimators`, `learning_rate`, `max_depth`, `subsample`, `colsample_bytree`, `min_child_weight`, `reg_lambda`. It used the same shuffled 5-fold CV and `refit=False`. `early_stopping_rounds` was not used anywhere in this task, so no cross-validated estimator had an invalid validation set.

| Run | Parameters | Mean CV RMSE | Std CV RMSE | ETA val RMSE |
|---|---|---|---|---|
| RAND_01 | {"colsample_bytree":0.749816047538945,"learning_rate":0.2536999076681772,"max_depth":4,"min_child_weight":8,"n_estimators":288,"reg_lambda":0.24400607090817547,"subsample":0.7783331011414365} | 6.551735 | 0.169745 | 6.392925 |
| RAND_02 | {"colsample_bytree":0.6399899663272012,"learning_rate":0.04768329952832197,"max_depth":6,"min_child_weight":4,"n_estimators":459,"reg_lambda":0.679657809075816,"subsample":0.608233797718321} | 6.340270 | 0.184986 | 6.178914 |
| RAND_03 | {"colsample_bytree":0.9879639408647978,"learning_rate":0.16967533607196555,"max_depth":7,"min_child_weight":2,"n_estimators":291,"reg_lambda":9.307782732027235,"subsample":0.8469926038510867} | 6.661481 | 0.170176 | 6.488947 |
| RAND_04 | {"colsample_bytree":0.8446612641953124,"learning_rate":0.010243250407033817,"max_depth":2,"min_child_weight":1,"n_estimators":158,"reg_lambda":0.039759772143180966,"subsample":0.6186662652854461} | 8.842567 | 0.153000 | 8.766551 |
| RAND_05 | {"colsample_bytree":0.9895022075365837,"learning_rate":0.02207148196910116,"max_depth":7,"min_child_weight":3,"n_estimators":463,"reg_lambda":0.11400863701127326,"subsample":0.836965827544817} | 6.273170 | 0.180006 | 6.079244 |
| RAND_06 | {"colsample_bytree":0.6185801650879991,"learning_rate":0.07896186801026692,"max_depth":6,"min_child_weight":9,"n_estimators":266,"reg_lambda":0.0011299516083106617,"subsample":0.9768807022739411} | 6.334844 | 0.188199 | 6.103649 |
| RAND_07 | {"colsample_bytree":0.8253152871382157,"learning_rate":0.037094276752507684,"max_depth":3,"min_child_weight":5,"n_estimators":485,"reg_lambda":0.5456725485601477,"subsample":0.7760609974958406} | 6.125949 | 0.173882 | 5.944686 |
| RAND_08 | {"colsample_bytree":0.6488152939379115,"learning_rate":0.05388108577817234,"max_depth":8,"min_child_weight":3,"n_estimators":305,"reg_lambda":0.036664218320637224,"subsample":0.672894435115225} | 6.441834 | 0.150196 | 6.268999 |
| RAND_09 | {"colsample_bytree":0.902144564127061,"learning_rate":0.04246261917649187,"max_depth":7,"min_child_weight":10,"n_estimators":359,"reg_lambda":0.0054880470007660455,"subsample":0.9878338511058234} | 6.330823 | 0.176607 | 6.146891 |
| RAND_10 | {"colsample_bytree":0.9100531293444458,"learning_rate":0.24420460844911424,"max_depth":7,"min_child_weight":4,"n_estimators":369,"reg_lambda":0.8111253665497066,"subsample":0.7306163075223342} | 7.027907 | 0.165504 | 6.887179 |
| RAND_11 | {"colsample_bytree":0.8281775897621597,"learning_rate":0.05879431781724018,"max_depth":7,"min_child_weight":8,"n_estimators":312,"reg_lambda":0.03586816498627549,"subsample":0.7085396127095583} | 6.385505 | 0.187395 | 6.213894 |
| RAND_12 | {"colsample_bytree":0.9314950036607718,"learning_rate":0.03364867144187954,"max_depth":5,"min_child_weight":9,"n_estimators":256,"reg_lambda":1.6172900811143154,"subsample":0.6298202574719083} | 6.137924 | 0.161411 | 5.979333 |
| RAND_13 | {"colsample_bytree":0.9947547746402069,"learning_rate":0.13826083091896751,"max_depth":5,"min_child_weight":8,"n_estimators":162,"reg_lambda":1.8274508859816028,"subsample":0.8827429375390468} | 6.323406 | 0.157423 | 6.140773 |
| RAND_14 | {"colsample_bytree":0.8916028672163949,"learning_rate":0.13780336485751998,"max_depth":6,"min_child_weight":10,"n_estimators":330,"reg_lambda":0.4020759548749851,"subsample":0.9659838702175123} | 6.548213 | 0.199361 | 6.343717 |
| RAND_15 | {"colsample_bytree":0.9400154311159197,"learning_rate":0.04612040833253006,"max_depth":2,"min_child_weight":7,"n_estimators":161,"reg_lambda":0.01998634077852888,"subsample":0.8918424713352255} | 6.221580 | 0.155442 | 6.086490 |
| RAND_16 | {"colsample_bytree":0.8550229885420852,"learning_rate":0.20441878352493792,"max_depth":2,"min_child_weight":3,"n_estimators":200,"reg_lambda":7.70634382560738,"subsample":0.9395655297064336} | 6.127261 | 0.174257 | 5.988784 |
| RAND_17 | {"colsample_bytree":0.8886918084659492,"learning_rate":0.022314046859113604,"max_depth":7,"min_child_weight":7,"n_estimators":382,"reg_lambda":0.12329098365270515,"subsample":0.7710164073434198} | 6.238609 | 0.159757 | 6.069478 |
| RAND_18 | {"colsample_bytree":0.610167650697638,"learning_rate":0.01443340240633889,"max_depth":8,"min_child_weight":7,"n_estimators":340,"reg_lambda":0.018089390092767135,"subsample":0.8034282764658811} | 6.244818 | 0.143917 | 6.083632 |
| RAND_19 | {"colsample_bytree":0.9630265895704372,"learning_rate":0.02334720250903525,"max_depth":6,"min_child_weight":4,"n_estimators":112,"reg_lambda":0.0020319809838424984,"subsample":0.7159005811655073} | 6.285187 | 0.148588 | 6.176574 |
| RAND_20 | {"colsample_bytree":0.6644885149016018,"learning_rate":0.23619797107806514,"max_depth":6,"min_child_weight":9,"n_estimators":233,"reg_lambda":0.06700979385989832,"subsample":0.6873761748867334} | 6.791566 | 0.155011 | 6.568245 |

Lowest XGBoost CV RMSE: RAND_07 at 6.125949 minutes; its ETA validation RMSE was 5.944686 minutes.

### Experiment log

`experiments/experiment_log.csv` contains 33 runs: 12 exhaustive Ridge runs, 20 sampled XGBoost runs and one FINAL row. All rows use the same 64-character `data_version` SHA-256: `3d3b2e3f208297e3a48cd12996405186d210c3208798598dd342426a03b6ca52`. Test metric columns are empty in every candidate row and populated only in FINAL.

### Model comparison and selection rationale

Candidates were ranked before any test evaluation by a transparent 50/50 average of mean CV RMSE and ETA validation RMSE, both computed from training data only. This uses CV to check fold stability and the held-out ETA split to check generalisation without touching the Part A test set.

| Rank | Run | Model | Mean CV RMSE | ETA val RMSE | Selection score |
|---|---|---|---|---|---|
| 1 | GRID_10 | Ridge | 6.020888 | 5.873171 | 5.947030 |
| 2 | GRID_09 | Ridge | 6.020609 | 5.874259 | 5.947434 |
| 3 | GRID_08 | Ridge | 6.020834 | 5.874836 | 5.947835 |
| 4 | GRID_07 | Ridge | 6.020933 | 5.875028 | 5.947981 |
| 5 | GRID_06 | Ridge | 6.020964 | 5.875086 | 5.948025 |
| 6 | GRID_05 | Ridge | 6.020973 | 5.875102 | 5.948038 |
| 7 | GRID_04 | Ridge | 6.020975 | 5.875107 | 5.948041 |
| 8 | GRID_03 | Ridge | 6.020976 | 5.875108 | 5.948042 |
| 9 | GRID_02 | Ridge | 6.020976 | 5.875109 | 5.948043 |
| 10 | GRID_01 | Ridge | 6.020976 | 5.875109 | 5.948043 |
| 11 | GRID_11 | Ridge | 6.028673 | 5.876633 | 5.952653 |
| 12 | GRID_12 | Ridge | 6.080939 | 5.923498 | 6.002218 |
| 13 | RAND_07 | XGBRegressor | 6.125949 | 5.944686 | 6.035318 |
| 14 | RAND_16 | XGBRegressor | 6.127261 | 5.988784 | 6.058023 |
| 15 | RAND_12 | XGBRegressor | 6.137924 | 5.979333 | 6.058628 |
| 16 | RAND_15 | XGBRegressor | 6.221580 | 6.086490 | 6.154035 |
| 17 | RAND_17 | XGBRegressor | 6.238609 | 6.069478 | 6.154044 |
| 18 | RAND_18 | XGBRegressor | 6.244818 | 6.083632 | 6.164225 |
| 19 | RAND_05 | XGBRegressor | 6.273170 | 6.079244 | 6.176207 |
| 20 | RAND_06 | XGBRegressor | 6.334844 | 6.103649 | 6.219247 |
| 21 | RAND_19 | XGBRegressor | 6.285187 | 6.176574 | 6.230881 |
| 22 | RAND_13 | XGBRegressor | 6.323406 | 6.140773 | 6.232090 |
| 23 | RAND_09 | XGBRegressor | 6.330823 | 6.146891 | 6.238857 |
| 24 | RAND_02 | XGBRegressor | 6.340270 | 6.178914 | 6.259592 |
| 25 | RAND_11 | XGBRegressor | 6.385505 | 6.213894 | 6.299699 |
| 26 | RAND_08 | XGBRegressor | 6.441834 | 6.268999 | 6.355416 |
| 27 | RAND_14 | XGBRegressor | 6.548213 | 6.343717 | 6.445965 |
| 28 | RAND_01 | XGBRegressor | 6.551735 | 6.392925 | 6.472330 |
| 29 | RAND_03 | XGBRegressor | 6.661481 | 6.488947 | 6.575214 |
| 30 | RAND_20 | XGBRegressor | 6.791566 | 6.568245 | 6.679906 |
| 31 | RAND_10 | XGBRegressor | 7.027907 | 6.887179 | 6.957543 |
| 32 | RAND_04 | XGBRegressor | 8.842567 | 8.766551 | 8.804559 |

Chosen configuration: **GRID_10**, **Ridge**, parameters `{"alpha":8.111308307896856}`. It had mean CV RMSE 6.020888, CV standard deviation 0.180433 and ETA validation RMSE 5.873171 minutes, giving the lowest training-only selection score of 5.947030. Its validation RMSE was preserved from the 80% ETA fit before the full-training refit; the full-training fit RMSE was 5.988321 minutes.

### Final test evaluation

The chosen configuration was refitted on all 9568 training rows and then evaluated once on `data/test.csv`. No test metric entered any search, comparison, threshold or model choice.

| Metric | Value |
|---|---|
| Test RMSE | 5.967371 minutes |
| Test MAE | 4.610441 minutes |
| Test R-squared | 0.830051 |
| Baseline test RMSE from Task 1 | 14.475624 minutes |
| Maximum RMSE for 30% reduction | 10.132937 minutes |
| Observed RMSE reduction | 58.776414% |

The final model meets the 30 percent RMSE reduction criterion: test RMSE 5.967371 is at most the Task 1 threshold 10.132937 minutes. These three test metrics agree exactly with the FINAL row of `experiments/experiment_log.csv`. The baseline and Random Forest test figures from Tasks 1 and 5 remain reporting figures in this report only and were not written to the log.

### Task 6 verification

| Check | Result |
|---|---|
| At least 12 experiment runs | True |
| Exact required columns | True |
| All data_version values are the train SHA-256 | True |
| Exactly one FINAL row | True |
| Non-FINAL test metrics empty | True |
| FINAL has all three test metrics | True |
| FINAL is not baseline or Random Forest | True |
| Grid search exhausted its defined grid | True |
| Random search sampled at least 20 configurations | True |
| Same ETA split helper reused | True |
| FINAL val RMSE from chosen 80% fit before full refit | True |
| Test read and evaluated once after selection | True |
| No early_stopping_rounds in any estimator | True |
| Tasks 1-5 report prefix intact | True |
<!-- STAGE1_TASK6_END -->
<!-- STAGE1_TASK7_START -->
## Stage 1 Task 7: residual and segment analysis

### Final model and prediction provenance

The single FINAL row of `experiments/experiment_log.csv` identifies `Ridge` with parameters `{"alpha":8.111308307896856}`. No model, feature, threshold or hyperparameter was selected in this task. Task 8's saved pipeline artefact does not exist yet, so this unchanged FINAL configuration was deterministically re-instantiated on the same full Part A training split to obtain row-level test predictions. Its recomputed test RMSE, MAE and R-squared matched the FINAL row to six decimal places before any segment analysis was produced.

The residual is defined exactly as `actual delivery_time_min - predicted delivery_time_min`. Standard deviations here use the population convention with `ddof=0`.

### Overall residual analysis

| Metric | Value |
|---|---|
| Test orders | 2392 |
| Mean residual (minutes) | -0.105755 |
| Residual standard deviation (minutes) | 5.966434 |
| Test RMSE (minutes) | 5.967371 |
| Test MAE (minutes) | 4.610441 |

A positive residual means the actual delivery took longer than the estimate, so the customer waited longer than quoted. A negative residual means the order arrived earlier than the estimate. The mean residual is -0.105755 minutes, so the model slightly overestimates delivery time on average, while the residual standard deviation of 5.966434 minutes measures the typical scatter around that average.

In business language, a typical estimate is off by approximately 5.97 minutes (RMSE 5.967371), and the average directional error is -0.11 minutes.

### RMSE by city

| City | Test orders | RMSE (minutes) |
|---|---|---|
| Bengaluru | 445 | 5.999528 |
| Delhi | 466 | 6.218222 |
| Hyderabad | 449 | 5.855565 |
| Mumbai | 549 | 5.797056 |
| Pune | 483 | 5.984320 |

### RMSE by distance band

Cut points are exactly 5 km and 10 km: short means `distance_km <= 5`, medium means `5 < distance_km <= 10`, and long means `distance_km > 10`. Orders with missing `distance_km` are excluded from those three bands and reported separately as `Distance missing`.

| Distance band | Definition | Orders | RMSE (minutes) | Residual std |
|---|---|---|---|---|
| Short | distance_km <= 5 km | 1548 | 5.302265 | 5.298198 |
| Medium | 5 < distance_km <= 10 km | 640 | 5.971311 | 5.971023 |
| Long | distance_km > 10 km | 87 | 6.474645 | 6.460212 |
| Distance missing | distance_km is missing | 117 | 11.394315 | 11.394174 |

### Interpretation

The residual standard deviation rises from short to medium to long (5.298198, 5.971023 and 6.460212 minutes), so the spread of errors does grow with distance in these bands.

The actual band results are short 5.302265 minutes (n=1548), medium 5.971311 minutes (n=640), long 6.474645 minutes (n=87); the distance-missing group has RMSE 11.394315 minutes for 117 orders. Because the pattern is driven by the measured values rather than an assumed widening effect, the estimate should be presented with uncertainty, especially where the segment RMSE is largest.

A typical estimate is off by approximately 5.97 minutes, so customer-facing text should say the ETA is an estimate rather than a guarantee and should avoid false minute-level precision.

### Model limitations (exactly two sentences)

Overall performance is limited by unmodelled operational variation, and Distance missing is the least reliable reported segment with RMSE 11.394315 minutes. Customers in that segment should receive a wider estimate range rather than a precise-looking single minute value.

### Task 7 verification

| Check | Result |
|---|---|
| FINAL model and config reused | True |
| Logged test metrics reproduced | True |
| No duplicate or silently removed test rows | True |
| Residuals are actual minus predicted | True |
| City RMSE values recomputed correctly | True |
| Distance bands cover non-missing distances exactly once | True |
| Missing distances reported separately | True |
| Distance segment counts sum to full test size | True |
| RMSE and residual std recomputed correctly | True |
| No new selection or tuning calls | True |
| Experiment log unchanged | True |
| Datasets unchanged | True |
| Tasks 1-6 report prefix intact | True |
<!-- STAGE1_TASK7_END -->
<!-- STAGE1_TASK8_START -->
## Stage 1 Task 8: final artefact

### Final selected model

The single FINAL row of `experiments/experiment_log.csv` selects `Ridge` with parameters `{"alpha":8.111308307896856}`. This is the unchanged Task 6 configuration. It was refitted on all 9568 rows of `data/train.csv`; the test set was not used for fitting.

### Saved artefact

| Property | Value |
|---|---|
| Artefact path | models/eta_pipeline.joblib |
| File size | 0.0034885406494140625 MB (3658 bytes) |
| SHA-256 | a93ff113387962a63ecf16f16dd23924a568de8608f317afe768128666188cc1 |
| Reload succeeded | True |
| Prediction shape | (5,) |
| Predictions finite | True |
| Feature-engineering step | FunctionTransformer(build_features, kw_args={'freq_counts': ...}) |
| Preprocessing step | ColumnTransformer with drop='first' one-hot encoding |
| Selected estimator | Ridge(alpha=8.111308307896856) |
| Frequency dictionary preserved | True |
| Reload predictions match in-memory pipeline | True |

The complete pipeline includes `build_features` as the first step through `FunctionTransformer(..., kw_args={'freq_counts': ...})`, the Task 2 fitted preprocessing, and the selected Ridge estimator. The embedded restaurant-frequency dictionary is the same dictionary computed from the training split in Tasks 2-7.

### Reload and prediction verification

Reloading `models/eta_pipeline.joblib` succeeded and predicting the first 5 rows of `data/test.csv` produced the following values:

| Test row | order_id | Predicted delivery time (minutes) |
|---|---|---|
| 1 | 106814 | 67.391740 |
| 2 | 106821 | 57.849627 |
| 3 | 110107 | 50.759217 |
| 4 | 106452 | 43.545285 |
| 5 | 103582 | 63.548388 |

All five predictions were finite, had shape `(5,)`, and matched the in-memory pipeline's predictions. The reloaded pipeline still contained the feature-engineering step, preprocessing step and Ridge estimator, and its embedded training frequency dictionary compared equal to the dictionary used during fitting.

### Security warning

A model file must never be loaded from an untrusted source: joblib and pickle deserialization can execute arbitrary malicious code.

### Final Stage 1 success criterion

From the FINAL experiment-log row, test RMSE is 5.967371 minutes. Task 1's baseline was 14.475624 minutes and the maximum RMSE for a 30 percent reduction was 10.132937 minutes. The final model meets the criterion, with an observed reduction of 58.776416 percent.

### Task 8 verification

| Check | Result |
|---|---|
| Artefact exists | True |
| File size below 25 MB | True |
| SHA-256 matches saved file | True |
| Reloaded pipeline loads successfully | True |
| Five predictions are finite with shape (5,) | True |
| Pipeline contains feature engineering, preprocessing and Ridge | True |
| Training frequency dictionary survives serialization | True |
| Reload predictions match in-memory fit | True |
| FINAL log row unchanged | True |
| No Part A files or datasets modified | True |
| Tasks 1-7 report prefix intact | True |
| No new model selection or tuning calls | True |
<!-- STAGE1_TASK8_END -->

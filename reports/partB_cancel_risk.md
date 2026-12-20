<!-- STAGE2_TASK9_START -->
## Stage 2 Task 9: framing and imbalance diagnostics

### Problem framing

The model will predict whether an order will be cancelled, using only information available at order time. The verified encoding in both Part A files is `cancelled=0` for a completed order and `cancelled=1` for a cancelled order, so `1` is the positive class and `0` is the negative class. The business purpose is to proactively identify risky orders so operations can confirm them before a rider is wasted on a cancellation.

Task 9 fits no predictive feature pipeline. The Stage 1 leakage register was inspected and remains untouched: `prep_time_min`, `rider_load`, `delivery_time_min`, `cancelled` and `refund_issued` are excluded, restaurant frequency is learned from training data only, linear models use `drop="first"`, and tree models keep full one-hot encoding. These leak-free decisions will be reused from the existing `src/features.py` code path in later tasks.

### Training class counts

| Dataset | Total orders | Cancelled (positive, 1) | Not cancelled (negative, 0) | Positive percent | Negative percent |
|---|---|---|---|---|---|
| data/train.csv | 9568 | 626 | 8942 | 6.542642% | 93.457358% |

### Test class counts

| Dataset | Total orders | Cancelled (positive, 1) | Not cancelled (negative, 0) | Positive percent | Negative percent |
|---|---|---|---|---|---|
| data/test.csv | 2392 | 157 | 2235 | 6.563545% | 93.436455% |

The test counts and rates above are reporting-only diagnostics. They were not used for fitting, feature selection, tuning, threshold choice or model selection.

### Never-cancelled dummy classifier

The training majority class is `0`, which is `not cancelled`. A `DummyClassifier(strategy='most_frequent')` fitted to the training labels alone always predicts that class on both datasets.

| Classifier | Dataset | Accuracy | Use |
|---|---|---|---|
| DummyClassifier(strategy='most_frequent') | Training set | 0.934574 (93.457358%) | Fit on training labels only |
| DummyClassifier(strategy='most_frequent') | Test set | 0.934365 (93.436455%) | Reporting only; not used for any decision |

Accuracy alone is therefore insufficient for cancellation prediction because the dummy is highly accurate while identifying no positive cancellations.

### No-skill precision-recall AUC

| Quantity | Value | Source |
|---|---|---|
| No-skill PR-AUC reference | 0.065426 | Training positive rate = 626 / 9568 |

A no-skill classifier's precision-recall baseline equals the positive-class prevalence because its expected precision is the positive-class rate regardless of the threshold. The reference above is derived from the training positive rate only, never from test prevalence.

### Metric choice (exactly two sentences)

- Accuracy is a poor headline metric because the never-cancelled dummy already achieves high accuracy while finding no cancellations, and ROC-AUC can look favourable because it averages over many thresholds dominated by the abundant negative class.
- Precision-recall AUC is preferred because it summarises precision and recall across thresholds for the rare cancelled class, exposing missed cancellations and false alarms that headline accuracy hides.

### Stage 1 completion evidence

| Evidence | Value |
|---|---|
| Artefact path | models/eta_pipeline.joblib |
| Artefact size | 3658 bytes |
| Artefact SHA-256 | a93ff113387962a63ecf16f16dd23924a568de8608f317afe768128666188cc1 |
| Stage 1 report unchanged | True |

### Task 9 verification

| Check | Result |
|---|---|
| cancelled has only expected binary labels | True |
| Positive class is cancelled=1 | True |
| Class counts sum to each dataset total | True |
| Percentages sum to 100 within tolerance | True |
| Dummy always predicts the majority class | True |
| Dummy accuracy calculated correctly | True |
| No-skill PR-AUC equals training positive rate | True |
| No test data used for fitting, selection or tuning | True |
| Stage 1 and Part A files unchanged | True |
| Stage 1 artifact evidence verified | True |
<!-- STAGE2_TASK9_END -->
<!-- STAGE2_TASK10_START -->
## Stage 2 Task 10: leakage audit with evidence

### Intentionally leaky demonstration

**This is an intentionally leaky demonstration model, NOT a valid cancellation model.** It was created only to show how misleading a downstream outcome can look if it is accidentally used as an order-time predictor.

A plain `LogisticRegression()` with default settings was fitted once on `data/train.csv` using exactly two feature columns, `refund_issued` and `delivery_time_min`, with `cancelled` as the target. No scaling, imputation, resampling, parameter search, cross-validation or threshold selection was applied. The fitted model's positive-class probabilities were generated for `data/test.csv`, and `roc_auc_score` compared those probabilities with the test labels.

| Quantity | Value | Status |
|---|---|---|
| Intentionally leaky demonstration test ROC-AUC | 0.995486 | Reporting-only evidence; not a valid cancellation model |

Full-precision value: `0.9954858290941735`. The fitted estimator reported `feature_names_in_ = ['refund_issued', 'delivery_time_min']` and produced finite positive-class probabilities with shape `(2392,)`.

This test ROC-AUC is a reporting-only leakage demonstration. It was not used to select a model, tune parameters, choose thresholds, alter features or make any later modelling decision, and the demonstration model was not saved as the final cancellation pipeline.

### Why the two columns leak

`refund_issued` is not available when the order is first placed; it is a downstream event associated with the order outcome. `delivery_time_min` is not known at order time because the delivery has not yet been completed. Including either feature would allow the model to use information unavailable at the actual prediction moment. A high ROC-AUC from this demonstration therefore does not represent genuine order-time predictive performance.

### Removal from all subsequent Stage 2 modelling

Both `refund_issued` and `delivery_time_min` are excluded from every subsequent Stage 2 model. The leak-free feature set established in Stage 1 is reused unchanged through `src/features.py`: `build_features` is the first pipeline step, restaurant frequency is learned from training data only, numeric columns use median imputation and standard scaling, categorical columns use constant imputation and one-hot encoding, linear models use `drop="first"`, and tree models keep full one-hot encoding. All preprocessing statistics remain fitted on training data only, the Part A split is unchanged, and the Stage 1 ETA model is unchanged.

| Proof | Value |
|---|---|
| Leak-free engineered columns checked | 19 |
| Excluded source columns checked | `refund_issued`, `delivery_time_min`, `prep_time_min`, `rider_load` |

| Feature group | Columns |
|---|---|
| Numeric | `items`, `order_value_inr`, `distance_km`, `hour`, `hour_sin`, `hour_cos`, `peak_hour`, `restaurant_freq`, `distance_rain`, `distance_heavy_rain`, `rating`, `avg_prep_min`, `price_tier`, `promo_used` |
| Categorical | `city`, `weather`, `payment_mode`, `cuisine`, `distance_bin` |

### Updated leakage register

The following rows are the new exclusions added to the leakage register in both reports:

| Column | Decision | Reason |
|---|---|---|
| refund_issued | Excluded | Downstream outcome information unavailable at order time |
| delivery_time_min | Excluded | Actual delivery duration is only known after delivery |

The existing availability decisions for `prep_time_min` and `rider_load` are preserved exactly:

| Column | Decision | Known at estimate time? | Reason |
|---|---|---|---|
| prep_time_min | Excluded | Not reliably known | This is the realised order-specific preparation time, not a quote-time input. Restaurant-level avg_prep_min from restaurants.csv is kept instead. |
| rider_load | Excluded | Not reliably known | This reflects the eventual assigned rider's load after dispatch, so it is not safely available at quote time. |

### Task 10 verification

| Check | Result |
|---|---|
| Demonstration uses exactly refund_issued and delivery_time_min | True |
| Demonstration fitted only on training data | True |
| ROC-AUC uses test labels and predicted probabilities | True |
| Both leakage features excluded from leak-free features | True |
| prep_time_min and rider_load decisions match Stage 1 | True |
| No test metric used for model selection | True |
| Demonstration model not saved | True |
| Task 9 report content remains intact | True |
| Stage 1 report unchanged except leakage addendum | True |
| Stage 1 ETA artefact unchanged | True |
| No Part A dataset modified | True |
<!-- STAGE2_TASK10_END -->
<!-- STAGE2_TASK11_START -->
## Stage 2 Task 11: logistic regression

### Methodology common to both models

Both models used complete scikit-learn pipelines whose first step was the existing Stage 1 `build_features` function with the training-only restaurant-frequency dictionary. The `ColumnTransformer` used median imputation and standard scaling for numeric columns, constant imputation and `OneHotEncoder(drop="first", handle_unknown="ignore")` for categorical columns, and `cancelled=1` was treated as the positive class. The engineered feature columns were exactly the 19 leak-free Stage 1 columns; `refund_issued` and `delivery_time_min` were excluded.

Each pipeline was fitted only on `data/train.csv` and its cancelled labels. Test rows were used only for evaluation. For both models, a class was produced by the fixed rule `P(cancelled) >= 0.5`, and this rule was checked to equal `pipeline.predict(test)` on every test row.

### Default Logistic Regression

The first estimator was `LogisticRegression()` with all default settings.

|  | Predicted 0 | Predicted 1 |
|---|---|---|
| Actual 0 (not cancelled) | 2235 | 0 |
| Actual 1 (cancelled) | 154 | 3 |

| Metric | Value | Definition |
|---|---|---|
| Precision | 1.000000000000 | TP / (TP + FP) |
| Recall | 0.019108280255 | TP / (TP + FN) |
| F1 | 0.037500000000 | 2PR / (P + R) |

### Class-weighted Logistic Regression

The second estimator was identical except that it used `LogisticRegression(class_weight="balanced")`.

|  | Predicted 0 | Predicted 1 |
|---|---|---|
| Actual 0 (not cancelled) | 1579 | 656 |
| Actual 1 (cancelled) | 59 | 98 |

| Metric | Value | Definition |
|---|---|---|
| Precision | 0.129973474801 | TP / (TP + FP) |
| Recall | 0.624203821656 | TP / (TP + FN) |
| F1 | 0.215148188804 | 2PR / (P + R) |

### Five test orders: predicted classes versus probabilities

| Order ID | Actual label | Default predicted class | Default P(cancelled) | Weighted predicted class | Weighted P(cancelled) |
|---|---|---|---|---|---|
| 106814 | 0 | 0 | 0.076598 | 1 | 0.531799 |
| 106821 | 0 | 0 | 0.017249 | 0 | 0.179849 |
| 110107 | 0 | 0 | 0.024109 | 0 | 0.251587 |
| 106452 | 0 | 0 | 0.024338 | 0 | 0.253751 |
| 103582 | 1 | 0 | 0.081177 | 1 | 0.544881 |

`predict()` returns a class label, while `predict_proba()` returns one probability per class. The cancelled probability was taken from the column indexed by `model.classes_`, with `classes_ = [0, 1]` checked for both fitted estimators. Under the default 0.5 threshold, a cancelled probability above or equal to 0.5 becomes predicted class `1`; a probability below 0.5 becomes predicted class `0`.

### Manual metric verification

For both confusion matrices the cells were read as `[[TN, FP], [FN, TP]]`, using cancelled `1` as positive. Precision was computed as `TP / (TP + FP)`, recall as `TP / (TP + FN)`, and F1 as `2PR / (P + R)`, with zero denominators handled safely. The assertions compared each manual value with the scikit-learn value at a tolerance of `1e-12`.

| Model | Metric | Manual | Library | Absolute difference | Passed |
|---|---|---|---|---|---|
| Default Logistic Regression | precision | 1.000000000000 | 1.000000000000 | 0.00e+00 | True |
| Default Logistic Regression | recall | 0.019108280255 | 0.019108280255 | 0.00e+00 | True |
| Default Logistic Regression | f1 | 0.037500000000 | 0.037500000000 | 0.00e+00 | True |
| Class-weighted Logistic Regression | precision | 0.129973474801 | 0.129973474801 | 0.00e+00 | True |
| Class-weighted Logistic Regression | recall | 0.624203821656 | 0.624203821656 | 0.00e+00 | True |
| Class-weighted Logistic Regression | f1 | 0.215148188804 | 0.215148188804 | 2.78e-17 | True |

### Descriptive comparison

On these test rows the class-weighted model raises recall from 0.019108 to 0.624204, while precision moves from 1.000000 to 0.129973. These test results are reporting-only; they were not used to choose either model, tune parameters or change the threshold.

### Task 11 verification

| Check | Result |
|---|---|
| Both models use the leak-free Stage 1 feature list | True |
| refund_issued and delivery_time_min are excluded | True |
| Both pipelines use Stage 1 feature engineering and preprocessing | True |
| Both models fitted on training data only | True |
| Default model uses LogisticRegression default settings | True |
| Second model uses class_weight='balanced' | True |
| Both use the fixed 0.5 threshold | True |
| Five test orders shown for both models | True |
| Positive-class probability uses the correct class index | True |
| Manual metrics match library within 1e-12 | True |
| Task 9 and Task 10 sections remain intact | True |
| No Part A or Stage 1 artefacts modified | True |
| No tuning or model selection calls | True |
<!-- STAGE2_TASK11_END -->
<!-- STAGE2_TASK12_START -->
## Stage 2 Task 12: resampling inside the validation loop

### Shared cross-validation protocol

All five approaches used the same folds created once from `data/train.csv` only: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`. The exact split arrays were reused in the same order for every approach; no new split was created inside an approach. The Part A train/test split was unchanged, and the test set was never read, oversampled or used for model selection.

| Fold | Training rows | Validation rows |
|---|---|---|
| 1 | 7654 | 1914 |
| 2 | 7654 | 1914 |
| 3 | 7654 | 1914 |
| 4 | 7655 | 1913 |
| 5 | 7655 | 1913 |

`cancelled=1` is the positive class. Every pipeline was fitted only on that fold's training rows. The restaurant-frequency dictionary was recomputed from the fold's training rows, and median imputation, standard scaling, constant imputation and one-hot encoding were fitted inside each fold. Linear-family approaches kept the Stage 1 `drop="first"` one-hot design; tree-based approaches kept full one-hot encoding.

Hard-class metrics used the fixed threshold `P(cancelled) >= 0.5`. PR-AUC used `sklearn.metrics.average_precision_score(y_valid, P(cancelled))`, and ROC-AUC used `sklearn.metrics.roc_auc_score(y_valid, P(cancelled))`; both consumed predicted probabilities, not hard labels. The reported PR-AUC standard deviation is `numpy.std(fold_pr_auc_values, ddof=0)`, the population standard deviation across the five folds.

### Five compared approaches

| # | Approach | Estimator | One-hot design | Sampler |
|---|---|---|---|---|
| 1 | Logistic Regression (default) | `LogisticRegression()` | `drop="first"` | None |
| 2 | Logistic Regression (balanced) | `LogisticRegression(class_weight="balanced")` | `drop="first"` | None |
| 3 | Logistic Regression + SMOTE | `LogisticRegression()` | `drop="first"` | `SMOTE(random_state=42)` inside `imblearn.pipeline.Pipeline` |
| 4 | Random Forest (balanced) | `RandomForestClassifier(class_weight="balanced", random_state=42)` | full one-hot (`drop=None`) | None |
| 5 | XGBoost (scale_pos_weight) | `XGBClassifier(scale_pos_weight=<fold ratio>, random_state=42, eval_metric='logloss')` | full one-hot (`drop=None`) | None |

The XGBoost class weight was calculated per fold from that fold's training labels only as `scale_pos_weight = (y_fold == 0).sum() / (y_fold == 1).sum()`. The five actual values were:

| Fold | scale_pos_weight | Negative labels | Positive labels |
|---|---|---|---|
| 1 | 14.277445109780 | 7153 | 501 |
| 2 | 14.277445109780 | 7153 | 501 |
| 3 | 14.308000000000 | 7154 | 500 |
| 4 | 14.279441117764 | 7154 | 501 |
| 5 | 14.279441117764 | 7154 | 501 |

### Leakage-safe oversampling pipeline

Approach 3 used `imblearn.pipeline.Pipeline`; scikit-learn's own `Pipeline` was not used for that model. The actual fitted pipeline from fold 1 was:

```text
Pipeline(steps=[('features',
                 FunctionTransformer(func=<function build_features at 0x000002BDFA19C040>,
                                     kw_args={'freq_counts': {1: 25, 2: 45,
                                                              3: 32, 4: 38,
                                                              5: 35, 6: 46,
                                                              7: 36, 8: 36,
                                                              9: 32, 10: 21,
                                                              11: 24, 12: 27,
                                                              13: 38, 14: 41,
                                                              15: 36, 16: 31,
                                                              17: 27, 18: 28,
                                                              19: 25, 20: 27,
                                                              21: 31, 22: 47,
                                                              23: 31, 24: 41,
                                                              25: 29, 26: 25,
                                                              27: 33, 28: 39,
                                                              29: 26, 30: 34, ...}})),
                ('preprocess',
                 ColumnTransformer(transformers=[('n...
                                                   'promo_used']),
                                                 ('cat',
                                                  Pipeline(steps=[('imputer',
                                                                   SimpleImputer(fill_value='missing',
                                                                                 strategy='constant')),
                                                                  ('onehot',
                                                                   OneHotEncoder(drop='first',
                                                                                 handle_unknown='ignore',
                                                                                 sparse_output=False))]),
                                                  ['city', 'weather',
                                                   'payment_mode', 'cuisine',
                                                   'distance_bin'])],
                                   verbose_feature_names_out=False)),
                ('smote', CountingSMOTE(random_state=42)),
                ('model', LogisticRegression())])
```

The `SMOTE` step is after feature engineering and preprocessing and before the classifier. It was called exactly once during `fit` on the preprocessed fold-training matrix only. Counting instrumentation confirmed that validation predictions did not call `fit_resample` again and returned one probability per unchanged validation row. The validation fold and test set were never oversampled.

### Complete five-approach comparison

| Approach | Mean precision | Mean recall | Mean F1 | Mean PR-AUC | PR-AUC fold std | Mean ROC-AUC |
|---|---|---|---|---|---|---|
| Logistic Regression (default) | 0.394286 | 0.019175 | 0.036438 | 0.215371 | 0.040895 | 0.751871 |
| Logistic Regression (class_weight='balanced') | 0.141666 | 0.667657 | 0.233718 | 0.207822 | 0.034977 | 0.752974 |
| Logistic Regression + SMOTE | 0.137586 | 0.646908 | 0.226869 | 0.200653 | 0.035018 | 0.748369 |
| Random Forest (class_weight='balanced') | 0.227757 | 0.068724 | 0.105387 | 0.172799 | 0.020917 | 0.730829 |
| XGBoost (scale_pos_weight) | 0.211134 | 0.186933 | 0.197168 | 0.149264 | 0.015728 | 0.675756 |

All six values per approach are means or standard deviations computed from the five stored fold results; none is copied from an external run.

### Winner and near-tie analysis

**Winner by mean cross-validated PR-AUC: Logistic Regression (default)** with `0.215371`. The runner-up was Logistic Regression (class_weight='balanced') with `0.207822`.

The two highest mean PR-AUC values differ by 0.007549. The top approach's fold PR-AUC standard deviation is 0.040895. Because the difference is smaller than one fold standard deviation, this is explicitly a near-tie. The winner is still selected by the stated criterion: the highest mean CV PR-AUC, which is Logistic Regression (default).

### Business interpretation

At the fixed 0.5 threshold, the default logistic regression is conservative (mean precision 0.394286, mean recall 0.019175). The winner by mean CV PR-AUC, Logistic Regression (default), has mean precision 0.394286 and mean recall 0.019175. Class weighting and SMOTE deliberately shift the precision/recall balance: they recover more cancelled orders but usually flag more completed orders as well. The exact trade-off for every approach is in the table above; no test result was used to choose a model or threshold.

### Task 12 verification

| Check | Result |
|---|---|
| Exactly five approaches evaluated | True |
| Same StratifiedKFold splits reused | True |
| Five folds evaluated for every approach | True |
| CV config is n_splits=5, shuffle=True, random_state=42 | True |
| Oversampling occurs inside imblearn pipeline | True |
| No validation fold or test data oversampled | True |
| Preprocessing fitted inside each CV training fold | True |
| XGBoost scale_pos_weight uses training labels only | True |
| PR-AUC and ROC-AUC use predicted probabilities | True |
| Precision, recall and F1 use the 0.5 threshold | True |
| All six reported values come from actual fold results | True |
| Winner selected only by mean CV PR-AUC | True |
| Near-tie logic correctly applied | True |
| Leaky Task 10 features excluded | True |
| No test data read or used for selection | True |
| Task 9-11 report content remains intact | True |
| Stage 1 and Part A files remain unchanged | True |
| Task 13 not started | True |
<!-- STAGE2_TASK12_END -->
<!-- STAGE2_TASK13_START -->
## Stage 2 Task 13: interpretable tree and pruning

### Methodology common to both trees

Both models used the unchanged leak-free Stage 1 feature set through the existing `build_features` function, a training-only restaurant-frequency dictionary, median imputation with standard scaling for numeric columns, constant imputation with one-hot encoding for categorical columns, and full one-hot encoding (`drop=None`) appropriate for tree models. `refund_issued` and `delivery_time_min` remained excluded. `cancelled=1` is the positive class. Training and test PR-AUC were computed separately with `average_precision_score` on positive-class probabilities from `predict_proba`, never on hard labels.

### Unrestricted decision tree

The unrestricted estimator was `DecisionTreeClassifier(criterion='gini', random_state=42)` with default growth controls: `max_depth=None`, `min_samples_leaf=1`, `ccp_alpha=0.0`. It was fitted only on `data/train.csv`.

### Pruned decision tree

Pruning settings were chosen before `data/test.csv` was read, using only five-fold stratified cross-validation on `data/train.csv` (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`). For each candidate, restaurant frequencies were recomputed from that fold's training rows. The pre-declared grid contained 45 candidates: `max_depth` in `[3, 4, 6, 8, 12]`, `min_samples_leaf` in `[5, 15, 40]`, and `ccp_alpha` in `[0.0, 0.0002, 0.001]`. The winner by mean CV PR-AUC was `max_depth=4`, `min_samples_leaf=40`, `ccp_alpha=0.0`, with mean CV PR-AUC `0.163337197950` and fold standard deviation `0.016380062782`. The chosen configuration was then refitted on the full training set. No test metric was used to choose these settings.

### Training, test and gap comparison

| Tree | Train PR-AUC | Test PR-AUC | Absolute train-test gap |
|---|---|---|---|
| Unrestricted (Gini, no depth limit) | 1.000000000000 | 0.072375066835 | 0.927624933165 |
| Pruned (train-only CV) | 0.198750528690 | 0.144079636147 | 0.054670892543 |

Pruning reduced the absolute train-test PR-AUC gap from 0.927625 to 0.054671, so by this measure it reduced overfitting. The training PR-AUC also fell from 1.000000 to 0.198751, which is consistent with a less memorised tree.

### Manual root-node Gini verification

For the fitted unrestricted tree, root class counts came from `estimator.tree_.value[0]`. Proportions were `count / total`, manual Gini was `1 - sum(p_i**2)`, and the sklearn value came from `estimator.tree_.impurity[0]`. The assertion required `abs(manual_gini - sklearn_gini) < 1e-9`.

| Quantity | Value |
|---|---|
| Root class counts | {0: 8942, 1: 626} |
| Class proportions | {0: 0.9345735785953178, 1: 0.06542642140468227} |
| Manual Gini | 0.122291609574 |
| sklearn root Gini | 0.122291609574 |
| Absolute difference | 1.110e-16 |
| Assertion passed | True |

### Pruned tree rules (maximum displayed depth 4)

Feature names came from the fitted preprocessor (`38` columns). The text below was produced with `export_text(..., max_depth=4)`.

```text
|--- distance_km <= 1.29
|   |--- payment_mode_cod <= 0.50
|   |   |--- order_value_inr <= 0.10
|   |   |   |--- distance_heavy_rain <= 3.32
|   |   |   |   |--- class: 0
|   |   |   |--- distance_heavy_rain >  3.32
|   |   |   |   |--- class: 0
|   |   |--- order_value_inr >  0.10
|   |   |   |--- distance_heavy_rain <= 0.29
|   |   |   |   |--- class: 0
|   |   |   |--- distance_heavy_rain >  0.29
|   |   |   |   |--- class: 0
|   |--- payment_mode_cod >  0.50
|   |   |--- order_value_inr <= 0.05
|   |   |   |--- distance_heavy_rain <= 1.12
|   |   |   |   |--- class: 0
|   |   |   |--- distance_heavy_rain >  1.12
|   |   |   |   |--- class: 0
|   |   |--- order_value_inr >  0.05
|   |   |   |--- distance_km <= 0.41
|   |   |   |   |--- class: 0
|   |   |   |--- distance_km >  0.41
|   |   |   |   |--- class: 0
|--- distance_km >  1.29
|   |--- distance_heavy_rain <= 5.94
|   |   |--- order_value_inr <= -0.06
|   |   |   |--- payment_mode_cod <= 0.50
|   |   |   |   |--- class: 0
|   |   |   |--- payment_mode_cod >  0.50
|   |   |   |   |--- class: 0
|   |   |--- order_value_inr >  -0.06
|   |   |   |--- hour_sin <= -0.78
|   |   |   |   |--- class: 0
|   |   |   |--- hour_sin >  -0.78
|   |   |   |   |--- class: 0
|   |--- distance_heavy_rain >  5.94
|   |   |--- class: 0
```

### Operational interpretation

Operationally, the unrestricted tree is not a reliable order-time scorer: its test PR-AUC is 0.072375. The train-only-CV-pruned tree has test PR-AUC 0.144080 and a much smaller, readable rule set below. Neither tree changes the Task 12 winning approach; these are interpretability diagnostics, not a replacement selection result.

### Task 13 verification

| Check | Result |
|---|---|
| Both trees use the leak-free Stage 1 feature list | True |
| refund_issued and delivery_time_min are excluded | True |
| Both use the correct feature engineering and preprocessing | True |
| Unrestricted tree uses Gini with no depth limit | True |
| Pruned tree uses documented training-only CV settings | True |
| PR-AUC uses predicted probabilities | True |
| Training and test metrics are reported separately | True |
| Test data not used to select pruning parameters | True |
| Manual root Gini matches sklearn within 1e-9 | True |
| Pruned tree rules printed to depth at most 4 | True |
| Tasks 9-12 remain intact | True |
| Part A and Stage 1 files remain unchanged | True |
| Task 14 not started | True |
<!-- STAGE2_TASK13_END -->
<!-- STAGE2_TASK14_START -->
## Stage 2 Task 14: threshold tuning by business cost

### Selected model

The selected approach is **Logistic Regression (default)**, the Task 12 winner chosen by mean cross-validated PR-AUC `0.215371`. Task 12 called the top two approaches a near-tie, but the stated criterion still selected this model. No test result was used to change it. The same Stage 1 `build_features` pipeline, fold-derived restaurant frequency, median imputation, standard scaling, constant imputation and `OneHotEncoder(drop="first", handle_unknown="ignore")` design were reused unchanged, with `cancelled=1` positive.

### Out-of-fold training probabilities

Predictions were generated with `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on `data/train.csv` only. The folds were created once. For each fold, a fresh complete pipeline was fitted only on that fold's training rows; restaurant frequency was recomputed from those same rows. The fitted pipeline produced positive-class probabilities for its untouched validation fold. The probability column was selected by checking `model.classes_`, verified as `[0, 1]`. The winning approach has no SMOTE step, so no validation fold or test row was oversampled. Every training order received exactly one out-of-fold probability; no test data was read until after the threshold was selected.

| Fold | Training rows | Validation rows | Pipeline steps |
|---|---|---|---|
| 1 | 7654 | 1914 | features -> preprocess -> model |
| 2 | 7654 | 1914 | features -> preprocess -> model |
| 3 | 7654 | 1914 | features -> preprocess -> model |
| 4 | 7655 | 1913 | features -> preprocess -> model |
| 5 | 7655 | 1913 | features -> preprocess -> model |

### Business cost and threshold sweep

For every threshold, predictions came from `P(cancelled) >= threshold`. Total cost was `120 * FN + 15 * FP`, and cost per 1,000 orders was `(total cost / number of orders) * 1000`. All 91 thresholds from 0.05 through 0.95 inclusive, in 0.01 increments, were evaluated on the training OOF probabilities:

| Threshold | TP | FP | TN | FN | Total cost (INR) | Cost per 1,000 orders | Precision | Recall |
|---|---|---|---|---|---|---|---|---|
| 0.05 | 471 | 3497 | 5445 | 155 | 71055 | 7426.316890 | 0.118700 | 0.752396 |
| 0.06 | 437 | 2829 | 6113 | 189 | 65115 | 6805.497492 | 0.133803 | 0.698083 |
| 0.07 | 401 | 2336 | 6606 | 225 | 62040 | 6484.113712 | 0.146511 | 0.640575 |
| 0.08 | 368 | 1953 | 6989 | 258 | 60255 | 6297.554348 | 0.158552 | 0.587859 |
| 0.09 | 342 | 1664 | 7278 | 284 | 59040 | 6170.568562 | 0.170489 | 0.546326 |
| 0.10 | 318 | 1427 | 7515 | 308 | 58365 | 6100.020903 | 0.182235 | 0.507987 |
| 0.11 | 287 | 1215 | 7727 | 339 | 58905 | 6156.459030 | 0.191079 | 0.458466 |
| 0.12 | 263 | 1027 | 7915 | 363 | 58965 | 6162.729933 | 0.203876 | 0.420128 |
| 0.13 | 248 | 871 | 8071 | 378 | 58425 | 6106.291806 | 0.221626 | 0.396166 |
| 0.14 | 219 | 754 | 8188 | 407 | 60150 | 6286.580268 | 0.225077 | 0.349840 |
| 0.15 | 204 | 680 | 8262 | 422 | 60840 | 6358.695652 | 0.230769 | 0.325879 |
| 0.16 | 192 | 578 | 8364 | 434 | 60750 | 6349.289298 | 0.249351 | 0.306709 |
| 0.17 | 178 | 508 | 8434 | 448 | 61380 | 6415.133779 | 0.259475 | 0.284345 |
| 0.18 | 164 | 450 | 8492 | 462 | 62190 | 6499.790970 | 0.267101 | 0.261981 |
| 0.19 | 148 | 401 | 8541 | 478 | 63375 | 6623.641304 | 0.269581 | 0.236422 |
| 0.20 | 138 | 371 | 8571 | 488 | 64125 | 6702.027592 | 0.271120 | 0.220447 |
| 0.21 | 131 | 331 | 8611 | 495 | 64365 | 6727.111204 | 0.283550 | 0.209265 |
| 0.22 | 119 | 291 | 8651 | 507 | 65205 | 6814.903846 | 0.290244 | 0.190096 |
| 0.23 | 116 | 271 | 8671 | 510 | 65265 | 6821.174749 | 0.299742 | 0.185304 |
| 0.24 | 109 | 241 | 8701 | 517 | 65655 | 6861.935619 | 0.311429 | 0.174121 |
| 0.25 | 103 | 209 | 8733 | 523 | 65895 | 6887.019231 | 0.330128 | 0.164537 |
| 0.26 | 93 | 182 | 8760 | 533 | 66690 | 6970.108696 | 0.338182 | 0.148562 |
| 0.27 | 87 | 160 | 8782 | 539 | 67080 | 7010.869565 | 0.352227 | 0.138978 |
| 0.28 | 75 | 145 | 8797 | 551 | 68295 | 7137.855351 | 0.340909 | 0.119808 |
| 0.29 | 70 | 133 | 8809 | 556 | 68715 | 7181.751672 | 0.344828 | 0.111821 |
| 0.30 | 64 | 119 | 8823 | 562 | 69225 | 7235.054348 | 0.349727 | 0.102236 |
| 0.31 | 63 | 105 | 8837 | 563 | 69135 | 7225.647993 | 0.375000 | 0.100639 |
| 0.32 | 60 | 90 | 8852 | 566 | 69270 | 7239.757525 | 0.400000 | 0.095847 |
| 0.33 | 55 | 84 | 8858 | 571 | 69780 | 7293.060201 | 0.395683 | 0.087859 |
| 0.34 | 53 | 81 | 8861 | 573 | 69975 | 7313.440635 | 0.395522 | 0.084665 |
| 0.35 | 47 | 70 | 8872 | 579 | 70530 | 7371.446488 | 0.401709 | 0.075080 |
| 0.36 | 45 | 66 | 8876 | 581 | 70710 | 7390.259197 | 0.405405 | 0.071885 |
| 0.37 | 40 | 60 | 8882 | 586 | 71220 | 7443.561873 | 0.400000 | 0.063898 |
| 0.38 | 39 | 56 | 8886 | 587 | 71280 | 7449.832776 | 0.410526 | 0.062300 |
| 0.39 | 35 | 49 | 8893 | 591 | 71655 | 7489.025920 | 0.416667 | 0.055911 |
| 0.40 | 32 | 42 | 8900 | 594 | 71910 | 7515.677258 | 0.432432 | 0.051118 |
| 0.41 | 31 | 41 | 8901 | 595 | 72015 | 7526.651338 | 0.430556 | 0.049521 |
| 0.42 | 27 | 38 | 8904 | 599 | 72450 | 7572.115385 | 0.415385 | 0.043131 |
| 0.43 | 26 | 35 | 8907 | 600 | 72525 | 7579.954013 | 0.426230 | 0.041534 |
| 0.44 | 24 | 32 | 8910 | 602 | 72720 | 7600.334448 | 0.428571 | 0.038339 |
| 0.45 | 21 | 29 | 8913 | 605 | 73035 | 7633.256689 | 0.420000 | 0.033546 |
| 0.46 | 17 | 26 | 8916 | 609 | 73470 | 7678.720736 | 0.395349 | 0.027157 |
| 0.47 | 16 | 24 | 8918 | 610 | 73560 | 7688.127090 | 0.400000 | 0.025559 |
| 0.48 | 16 | 22 | 8920 | 610 | 73530 | 7684.991639 | 0.421053 | 0.025559 |
| 0.49 | 13 | 22 | 8920 | 613 | 73890 | 7722.617057 | 0.371429 | 0.020767 |
| 0.50 | 12 | 20 | 8922 | 614 | 73980 | 7732.023411 | 0.375000 | 0.019169 |
| 0.51 | 10 | 20 | 8922 | 616 | 74220 | 7757.107023 | 0.333333 | 0.015974 |
| 0.52 | 10 | 18 | 8924 | 616 | 74190 | 7753.971572 | 0.357143 | 0.015974 |
| 0.53 | 9 | 16 | 8926 | 617 | 74280 | 7763.377926 | 0.360000 | 0.014377 |
| 0.54 | 8 | 14 | 8928 | 618 | 74370 | 7772.784281 | 0.363636 | 0.012780 |
| 0.55 | 8 | 13 | 8929 | 618 | 74355 | 7771.216555 | 0.380952 | 0.012780 |
| 0.56 | 7 | 12 | 8930 | 619 | 74460 | 7782.190635 | 0.368421 | 0.011182 |
| 0.57 | 6 | 11 | 8931 | 620 | 74565 | 7793.164716 | 0.352941 | 0.009585 |
| 0.58 | 6 | 11 | 8931 | 620 | 74565 | 7793.164716 | 0.352941 | 0.009585 |
| 0.59 | 6 | 8 | 8934 | 620 | 74520 | 7788.461538 | 0.428571 | 0.009585 |
| 0.60 | 6 | 8 | 8934 | 620 | 74520 | 7788.461538 | 0.428571 | 0.009585 |
| 0.61 | 6 | 5 | 8937 | 620 | 74475 | 7783.758361 | 0.545455 | 0.009585 |
| 0.62 | 6 | 5 | 8937 | 620 | 74475 | 7783.758361 | 0.545455 | 0.009585 |
| 0.63 | 4 | 4 | 8938 | 622 | 74700 | 7807.274247 | 0.500000 | 0.006390 |
| 0.64 | 4 | 3 | 8939 | 622 | 74685 | 7805.706522 | 0.571429 | 0.006390 |
| 0.65 | 4 | 3 | 8939 | 622 | 74685 | 7805.706522 | 0.571429 | 0.006390 |
| 0.66 | 3 | 2 | 8940 | 623 | 74790 | 7816.680602 | 0.600000 | 0.004792 |
| 0.67 | 2 | 2 | 8940 | 624 | 74910 | 7829.222408 | 0.500000 | 0.003195 |
| 0.68 | 2 | 2 | 8940 | 624 | 74910 | 7829.222408 | 0.500000 | 0.003195 |
| 0.69 | 1 | 2 | 8940 | 625 | 75030 | 7841.764214 | 0.333333 | 0.001597 |
| 0.70 | 1 | 1 | 8941 | 625 | 75015 | 7840.196488 | 0.500000 | 0.001597 |
| 0.71 | 1 | 1 | 8941 | 625 | 75015 | 7840.196488 | 0.500000 | 0.001597 |
| 0.72 | 1 | 1 | 8941 | 625 | 75015 | 7840.196488 | 0.500000 | 0.001597 |
| 0.73 | 1 | 1 | 8941 | 625 | 75015 | 7840.196488 | 0.500000 | 0.001597 |
| 0.74 | 1 | 1 | 8941 | 625 | 75015 | 7840.196488 | 0.500000 | 0.001597 |
| 0.75 | 1 | 1 | 8941 | 625 | 75015 | 7840.196488 | 0.500000 | 0.001597 |
| 0.76 | 1 | 1 | 8941 | 625 | 75015 | 7840.196488 | 0.500000 | 0.001597 |
| 0.77 | 1 | 1 | 8941 | 625 | 75015 | 7840.196488 | 0.500000 | 0.001597 |
| 0.78 | 1 | 1 | 8941 | 625 | 75015 | 7840.196488 | 0.500000 | 0.001597 |
| 0.79 | 0 | 1 | 8941 | 626 | 75135 | 7852.738294 | 0.000000 | 0.000000 |
| 0.80 | 0 | 0 | 8942 | 626 | 75120 | 7851.170569 | 0.000000 | 0.000000 |
| 0.81 | 0 | 0 | 8942 | 626 | 75120 | 7851.170569 | 0.000000 | 0.000000 |
| 0.82 | 0 | 0 | 8942 | 626 | 75120 | 7851.170569 | 0.000000 | 0.000000 |
| 0.83 | 0 | 0 | 8942 | 626 | 75120 | 7851.170569 | 0.000000 | 0.000000 |
| 0.84 | 0 | 0 | 8942 | 626 | 75120 | 7851.170569 | 0.000000 | 0.000000 |
| 0.85 | 0 | 0 | 8942 | 626 | 75120 | 7851.170569 | 0.000000 | 0.000000 |
| 0.86 | 0 | 0 | 8942 | 626 | 75120 | 7851.170569 | 0.000000 | 0.000000 |
| 0.87 | 0 | 0 | 8942 | 626 | 75120 | 7851.170569 | 0.000000 | 0.000000 |
| 0.88 | 0 | 0 | 8942 | 626 | 75120 | 7851.170569 | 0.000000 | 0.000000 |
| 0.89 | 0 | 0 | 8942 | 626 | 75120 | 7851.170569 | 0.000000 | 0.000000 |
| 0.90 | 0 | 0 | 8942 | 626 | 75120 | 7851.170569 | 0.000000 | 0.000000 |
| 0.91 | 0 | 0 | 8942 | 626 | 75120 | 7851.170569 | 0.000000 | 0.000000 |
| 0.92 | 0 | 0 | 8942 | 626 | 75120 | 7851.170569 | 0.000000 | 0.000000 |
| 0.93 | 0 | 0 | 8942 | 626 | 75120 | 7851.170569 | 0.000000 | 0.000000 |
| 0.94 | 0 | 0 | 8942 | 626 | 75120 | 7851.170569 | 0.000000 | 0.000000 |
| 0.95 | 0 | 0 | 8942 | 626 | 75120 | 7851.170569 | 0.000000 | 0.000000 |

**Selected threshold: 0.10**. Minimum OOF cost was `58365` INR total, or `6100.020903` INR per 1,000 orders. There was no cost tie at the minimum; the unique lowest-cost threshold was selected.

### Test evaluation at the fixed threshold

After threshold selection, the winning pipeline was refitted on the complete training set and applied once to the test set. The selected threshold and the default 0.5 threshold were both evaluated only for reporting:

| Threshold | TN | FP | FN | TP | Total cost (INR) | Cost per 1,000 orders | Precision | Recall |
|---|---|---|---|---|---|---|---|---|
| Selected | 1884 | 351 | 79 | 78 | 14745 | 6164.297659 | 0.181818 | 0.496815 |
| 0.50 | 2235 | 0 | 154 | 3 | 18480 | 7725.752508 | 1.000000 | 0.019108 |

At the selected threshold 0.10, the test cost is 6164.297659 per 1,000 orders versus 7725.752508 at 0.5. Test recall changes from 0.019108 to 0.496815, and precision from 1.000000 to 0.181818. This is a reporting-only comparison; it did not influence the threshold choice.

The test metrics above are reporting-only and did not influence threshold selection.

### Saved threshold

The selected threshold was saved to `models/cancel_threshold.json` and reloaded successfully. The JSON records the selected threshold, positive class, FN/FP costs, cost unit, selection method and CV configuration:

```json
{
  "task": "Stage 2 Task 14",
  "selected_threshold": 0.1,
  "selected_model": "Logistic Regression (default)",
  "selection_basis": "training out-of-fold predicted probabilities only",
  "positive_class": 1,
  "negative_class": 0,
  "false_negative_cost_inr": 120,
  "false_positive_cost_inr": 15,
  "cost_unit": "INR per 1,000 orders",
  "cost_formula": "total_cost = 120 * FN + 15 * FP; cost_per_1000 = total_cost / n_orders * 1000",
  "selection_method": "minimum training out-of-fold business cost; tie-break by highest recall, then highest precision, then lowest threshold",
  "minimum_oof_total_cost_inr": 58365,
  "minimum_oof_cost_per_1000": 6100.020903010034,
  "tie_count": 1,
  "tied_thresholds": [
    0.1
  ],
  "cross_validation": {
    "method": "StratifiedKFold",
    "n_splits": 5,
    "shuffle": true,
    "random_state": 42
  }
}
```

### Task 14 verification

| Check | Result |
|---|---|
| All training rows have exactly one OOF probability | True |
| No missing or duplicate OOF predictions | True |
| StratifiedKFold uses 5 folds, shuffle=True and random_state=42 | True |
| Complete preprocessing fitted within each fold | True |
| SMOTE not applicable and absent from winning pipeline | True |
| All 91 thresholds evaluated | True |
| Cost formula is correct | True |
| Threshold selected only using OOF training predictions | True |
| Test data not used during threshold selection | True |
| Test metrics at both thresholds computed correctly | True |
| JSON exists, is valid and reloads successfully | True |
| Task 12 winning model unchanged | True |
| Leakage features excluded | True |
| Tasks 9-13 remain intact | True |
| Part A and Stage 1 files remain unchanged | True |
| Task 15 not started | True |
<!-- STAGE2_TASK14_END -->
<!-- STAGE2_TASK15_START -->
## Stage 2 Task 15: explanation with SHAP

### Selected tree-based model

Task 12 selected Logistic Regression (default), not XGBoost. Therefore a dedicated XGBoost classifier was fitted for this SHAP task. It used the unchanged leak-free Stage 1 feature engineering and tree preprocessing design, with `cancelled=1` as the positive class. `scale_pos_weight` was computed from the full training labels only as `(y_train == 0).sum() / (y_train == 1).sum() = 14.284345047923`. No test result was used to select or tune this model. `refund_issued` and `delivery_time_min` remained excluded.

### SHAP TreeExplainer methodology

The fitted XGBoost estimator was explained with `shap.TreeExplainer(..., model_output="raw")`. The explained sample was the complete test set used only for post-fit explanation, not for model selection. Positive SHAP values increase the model's cancellation log-odds and negative values decrease them. The installed SHAP output layout was `2-D (samples x features), binary XGBoost positive margin`. The base value and all SHAP sums are on the raw XGBoost log-odds margin scale.

### Feature preprocessing and transformed names

The pipeline applied `build_features` with training-derived restaurant frequency, median imputation plus standard scaling for numeric columns, constant imputation plus full one-hot encoding for categorical columns, and then XGBoost. The fitted preprocessor produced 38 transformed model inputs:

```text
items, order_value_inr, distance_km, hour, hour_sin, hour_cos, peak_hour, restaurant_freq, distance_rain, distance_heavy_rain, rating, avg_prep_min, price_tier, promo_used, city_Bengaluru, city_Delhi, city_Hyderabad, city_Mumbai, city_Pune, weather_clear, weather_heavy_rain, weather_missing, weather_rain, payment_mode_card, payment_mode_cod, payment_mode_upi, payment_mode_wallet, cuisine_Biryani, cuisine_Chinese, cuisine_Desserts, cuisine_North Indian, cuisine_Pizza, cuisine_South Indian, distance_bin_0-5, distance_bin_10-15, distance_bin_15+, distance_bin_5-10, distance_bin_missing
```

### Global top-five SHAP importance

Importance was the mean absolute SHAP value across all 2392 explained test rows, ranked by mean absolute value with feature-name tie-breaking.

| Rank | Feature name | Mean absolute SHAP value | Brief interpretation |
|---|---|---|---|
| 1 | distance_km | 0.842461452914 | delivery distance contribution |
| 2 | order_value_inr | 0.822127882901 | higher-value order amount contribution |
| 3 | payment_mode_cod | 0.496629636803 | cash-on-delivery indicator |
| 4 | avg_prep_min | 0.365556984969 | historical average preparation time for the restaurant |
| 5 | promo_used | 0.337115054990 | promotion-use flag |

### Three explained test orders

The highest-risk and lowest-risk orders were selected by predicted cancellation probability. The near-median order was the probability closest to the median of all test probabilities. Ties were broken by ascending order ID.

#### Highest predicted cancellation risk

Order ID `101038`, predicted cancellation probability `0.988779306412`, actual `cancelled=0`, SHAP base value `-0.030293613672` on the raw log-odds margin scale.

Top three signed contributions for the positive class:

| Rank | Feature name | Signed SHAP value | Direction |
|---|---|---|---|
| 1 | distance_heavy_rain | +2.170275449753 | increases cancellation risk |
| 2 | distance_km | +1.865634799004 | increases cancellation risk |
| 3 | payment_mode_cod | +0.472295522690 | increases cancellation risk |

#### Near-median predicted cancellation risk

Order ID `100768`, predicted cancellation probability `0.036786131561`, actual `cancelled=0`, SHAP base value `-0.030293613672` on the raw log-odds margin scale.

Top three signed contributions for the positive class:

| Rank | Feature name | Signed SHAP value | Direction |
|---|---|---|---|
| 1 | payment_mode_cod | -0.668861150742 | decreases cancellation risk |
| 2 | distance_km | -0.662280261517 | decreases cancellation risk |
| 3 | avg_prep_min | -0.610013663769 | decreases cancellation risk |

#### Lowest predicted cancellation risk

Order ID `109237`, predicted cancellation probability `0.000026794542`, actual `cancelled=0`, SHAP base value `-0.030293613672` on the raw log-odds margin scale.

Top three signed contributions for the positive class:

| Rank | Feature name | Signed SHAP value | Direction |
|---|---|---|---|
| 1 | distance_km | -2.531522035599 | decreases cancellation risk |
| 2 | order_value_inr | -1.957862257957 | decreases cancellation risk |
| 3 | hour | -1.746283888817 | decreases cancellation risk |

### SHAP additivity verification

For each selected order, the base value plus the sum of ALL feature contributions was compared with `model.predict(X_transformed, output_margin=True)`, the XGBoost log-odds margin. The required tolerance was `1e-4`.

| Selection | Order ID | Base value | Sum of all SHAP contributions | Raw model output (log-odds margin) | Absolute difference | Assertion passed |
|---|---|---|---|---|---|---|
| Highest predicted cancellation risk | 101038 | -0.030293613672 | 4.509006505221 | 4.478713512421 | 6.209e-07 | True |
| Near-median predicted cancellation risk | 100768 | -0.030293613672 | -3.234862138896 | -3.265154600143 | 1.152e-06 | True |
| Lowest predicted cancellation risk | 109237 | -0.030293613672 | -10.496988437168 | -10.527285575867 | 3.525e-06 | True |

### Plain-language operational interpretation

- For the highest-risk order, the model's attribution points to the heavy-rain distance pattern, the delivery distance and the cash-on-delivery indicator as raising the cancellation score.
- For the median-risk order, the model gives risk-reducing attributions to the payment-method, distance and restaurant preparation-time pattern, leaving it as a borderline queue case.
- For the lowest-risk order, the model's attribution lowers the cancellation score for its distance, order value and hour pattern, so it would not be prioritised for proactive intervention.

### Attribution note

SHAP values describe how this fitted model allocates each prediction among its inputs. They are model attributions and do not establish that any feature causes a cancellation.

### Task 15 verification

| Check | Result |
|---|---|
| TreeExplainer was used | True |
| Model is tree-based | True |
| Leak-free feature list is used | True |
| refund_issued and delivery_time_min are excluded | True |
| Feature names match transformed model input | True |
| Global top five ranked by mean absolute SHAP | True |
| Exactly three test orders selected as specified | True |
| Highest, near-median and lowest risks correctly identified | True |
| SHAP contributions are signed and feature-associated | True |
| Additivity assertions pass within 1e-4 | True |
| XGBoost raw outputs use output_margin=True | True |
| Test data not used for model selection or tuning | True |
| Exactly three operational interpretation sentences included | True |
| Tasks 9-14 remain intact | True |
| Part A and Stage 1 files remain unchanged | True |
| Task 14 threshold JSON unchanged | True |
| Task 16 not started | True |
<!-- STAGE2_TASK15_END -->
<!-- STAGE2_TASK16_START -->
## Stage 2 Task 16: save final fitted pipeline

### Selected model

The saved classifier is **Logistic Regression (default)**, the Task 12 winner selected by mean cross-validated PR-AUC `0.215371`. Task 12 declared the top two approaches a near-tie but still selected this model by the stated criterion. No test metric was used to change the choice. The selected configuration is `LogisticRegression()` with all default hyperparameters. There is no SMOTE step in the final prediction pipeline.

### Final pipeline configuration

The pipeline was fitted on the complete Part A training set only. The restaurant frequency dictionary was computed from `data/train.csv` only and embedded in the first step. The feature function and preprocessing design are unchanged from Stage 1 Task 2 and Tasks 9–15: `build_features` first, median imputation plus standard scaling for numeric features, constant imputation plus one-hot encoding with `drop='first'` and `handle_unknown='ignore'` for categorical features. `refund_issued` and `delivery_time_min` remain excluded.

```text
Pipeline(steps=[
    ('features', FunctionTransformer(build_features,
        kw_args={'freq_counts': <240 train-only restaurant counts>})),
    ('preprocess', ColumnTransformer(num=[SimpleImputer(median), StandardScaler()],
        cat=[SimpleImputer(constant='missing'),
             OneHotEncoder(drop='first', handle_unknown='ignore')])),
    ('model', LogisticRegression())
])
```

### Saved artefact

- Path: `models/cancel_pipeline.joblib`
- Serialisation: `joblib.dump(pipeline, path, compress=3)`
- Exact size: `3766` bytes = `0.003592` MB (`bytes / 1024²`)
- Size limit: strictly below `25` MB (`26214400` bytes)
- SHA-256: `0407bf7efe49f25f28916c1b03d1348a77c147ccc8f8f3ec043bc674b168df77`

### Reload and prediction verification

The saved file was reloaded successfully with `joblib.load`. The reloaded pipeline retained `build_features` as its first step, the exact training-only restaurant frequency dictionary, the fitted preprocessing components, and the default `LogisticRegression()` classifier. Positive-class probabilities were extracted from the `classes_` index for `cancelled=1`. The first five rows of `data/test.csv` produced the following probabilities; these are verification predictions only and did not influence model choice or the saved threshold.

| Row | Order ID | Actual cancelled | P(cancelled=1) |
|---|---|---|---|
| 1 | 106814 | 0 | 0.076597717726 |
| 2 | 106821 | 0 | 0.017248953871 |
| 3 | 110107 | 0 | 0.024108583203 |
| 4 | 106452 | 0 | 0.024338499418 |
| 5 | 103582 | 1 | 0.081176812554 |

### Threshold preservation

`models/cancel_threshold.json` was confirmed to exist, reloaded as valid JSON, and left unchanged. Its selected threshold remains `0.1` with positive class `1`, FN cost `120`, and FP cost `15`. The saved pipeline produces probabilities; the separately saved JSON supplies the business decision threshold.

### Security warning

Joblib/pickle files must never be loaded from untrusted sources because deserialization can execute malicious code.

### Task 16 verification

| Check | Result |
|---|---|
| models/cancel_pipeline.joblib exists | True |
| File size strictly below 25 MB | True |
| SHA-256 hash matches saved file | True |
| Reload succeeds | True |
| Five test-row predictions work | True |
| Probabilities finite and correctly shaped | True |
| Class 1 probability extracted correctly | True |
| build_features is the first pipeline step | True |
| Training frequency dictionary survives serialization | True |
| Complete pipeline fitted on training data only | True |
| refund_issued and delivery_time_min are excluded | True |
| models/cancel_threshold.json unchanged | True |
| Task 12 winning model unchanged | True |
| Tasks 9-15 remain intact | True |
| Part A and Stage 1 artefacts remain unchanged | True |
| Stage 3 not started | True |
<!-- STAGE2_TASK16_END -->

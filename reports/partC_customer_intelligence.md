<!-- PARTC_TASK1_START -->
# Part C Customer Intelligence

## Part C Task 1: customer segmentation using K-Means

### Objective

Standardise four customer behavioural features and compare K-Means segmentations for K=2 through K=7 using WCSS and the definition-based Dunn index. This report stops after Task 1; PCA, segment profiling and anomaly detection have not been started.

### Dataset and behavioural features

`data/customers.csv` contains `1800` customers and `4` clustering features. The exact features are: `monthly_orders, avg_order_value_inr, promo_share, late_night_share`. `customer_id`, `city` and all other columns were excluded from clustering. Missing-value checks found zero missing values, and all four selected columns are numeric.

| Check | Result |
|---|---|
| Customers | 1800 |
| Features used | 4 |
| Missing selected values | 0 |
| All selected dtypes numeric | True |
| customer_id excluded | True |

### Standardisation

A `sklearn.preprocessing.StandardScaler` was fitted on the four customer behavioural columns and then used to transform those same columns. The transformed matrix has approximately zero mean and unit population standard deviation for every column; all transformed values are finite.

| Feature | Scaled mean | Scaled standard deviation |
|---|---|---|
| monthly_orders | -0.000000000000 | 1.000000000000 |
| avg_order_value_inr | -0.000000000000 | 1.000000000000 |
| promo_share | 0.000000000000 | 1.000000000000 |
| late_night_share | -0.000000000000 | 1.000000000000 |

### K-Means configuration and Dunn index

K-Means was fitted separately for every K in `[2, 3, 4, 5, 6, 7]` on the standardised four-feature matrix with `n_init=10` and `random_state=42`. WCSS is the fitted model's `inertia_`. The Dunn index was calculated directly from the full Euclidean pairwise-distance matrix: the numerator is the minimum distance between any points in distinct clusters, and the denominator is the maximum distance between any two points within the same cluster. Singleton clusters have intra-cluster diameter zero. If all clusters had zero diameter, the implementation would return infinity when separated and zero otherwise; this dataset encountered no zero-denominator case.

| K | WCSS | Dunn Index |
|---|---|---|
| 2 | 3587.042519018880 | 0.174047724421 |
| 3 | 900.642646578128 | 0.334182493061 |
| 4 | 811.790502087768 | 0.010842120422 |
| 5 | 741.751326059050 | 0.013769650271 |
| 6 | 702.148664420634 | 0.028165402125 |
| 7 | 667.213075687313 | 0.028165402125 |

### WCSS elbow interpretation

WCSS falls from 3587.042519 at K=2 to 900.642647 at K=3, then the successive reductions are K=3->K=4: 88.852144, K=4->K=5: 70.039176, K=5->K=6: 39.602662, K=6->K=7: 34.935589. The largest early reduction is followed by smaller gains, so the elbow is around K=3.

### Selected K

K=3 is selected because it is the elbow point where the WCSS reduction begins to diminish, while its Dunn index is 0.334182493061. This provides a reasonable balance between compact clusters and separation; selecting by WCSS alone would ignore the observed separation criterion.

**Selected K: 3.**

### Task 1 verification

| Check | Result |
|---|---|
| Exactly four specified features used | True |
| customer_id excluded | True |
| StandardScaler fitted successfully | True |
| Standardised values finite | True |
| K-Means runs for K=2 through K=7 | True |
| Every model uses n_init=10 | True |
| Every model uses random_state=42 | True |
| WCSS matches inertia_ | True |
| Dunn uses actual pairwise Euclidean distances | True |
| No silhouette score used | True |
| All six result rows present | True |
| Selected K supported by WCSS and Dunn | True |
| Part A and Part B outputs unchanged | True |
| Part C Task 2 not started | True |
<!-- PARTC_TASK1_END -->
<!-- PARTC_TASK2_START -->
## Part C Task 2: segment profiles and dimensionality reduction

### Selected clustering solution

Task 1 selected **K=3**. The same four behavioural features, `StandardScaler`, K-Means `n_init=10`, and `random_state=42` were reused; no alternative K or clustering configuration was fitted.

### Segment profiles using original features

Every one of the 1,800 customers received exactly one of the three Task 1 cluster assignments. The profile means below use the original unscaled customer columns, not the standardised matrix.

| Cluster | Customers | Mean monthly_orders | Mean avg_order_value_inr | Mean promo_share | Mean late_night_share |
|---|---|---|---|---|---|
| 0 | 338 | 5.075976331361 | 647.267928994083 | 0.150118343195 | 0.401597633136 |
| 1 | 842 | 3.063040380048 | 280.618479809976 | 0.100843230404 | 0.054453681710 |
| 2 | 620 | 9.007887096774 | 421.313806451613 | 0.450790322581 | 0.097419354839 |

Cluster sizes sum to `1800`.

### Business names and actions

| Cluster | Business name | Why the name fits | Exactly one concrete action |
|---|---|---|---|
| 0 | Late-Night High-Value Customers | This segment has the highest average order value and late-night share, despite moderate monthly ordering. | Offer a late-evening VIP retention bundle with priority support to protect the segment's high-value orders. |
| 1 | Occasional Value Customers | This is the lowest-frequency, lowest-value segment and also has low promotion and late-night activity. | Send a low-cost reactivation offer aimed at generating a next order from these infrequent customers. |
| 2 | Frequent Promotion-Driven Customers | This segment orders most frequently and has the highest promotion share, with a comparatively strong average order value. | Target this segment with personalised limited-time bundles that reward frequent promotional ordering. |

### PCA on standardised behavioural features

PCA was fitted on all four columns of the same Task 1 standardised feature matrix. The explained-variance ratios and cumulative explained variance are:

| Component | Explained-variance ratio | Cumulative explained variance |
|---|---|---|
| 1 | 0.534105293222 | 0.534105293222 |
| 2 | 0.404573495904 | 0.938678789125 |
| 3 | 0.033699143225 | 0.972377932351 |
| 4 | 0.027622067649 | 1.000000000000 |

Explained-variance ratios sum to `1.000000000000`. The minimum number of components required to retain at least 95% of the variance is **3**.

### Two-dimensional PCA coordinates of cluster centroids

Each centroid below is the fitted K-Means centroid in the original four-dimensional standardised space transformed through the fitted PCA model.

| Cluster | Business Name | PC1 | PC2 |
|---|---|---|---|
| 0 | Late-Night High-Value Customers | 1.433959866151 | 2.230462750735 |
| 1 | Occasional Value Customers | -1.510578060601 | 0.039807225488 |
| 2 | Frequent Promotion-Driven Customers | 1.269723052043 | -1.270022731628 |

### PCA limitation

With only two principal components, some information from the four behavioural dimensions is necessarily lost. PCA maximises variance rather than customer-segment separation or business interpretability, so its coordinates should not be treated as an optimal business segmentation.

### Task 2 verification

| Check | Result |
|---|---|
| Selected K matches Task 1 | True |
| Every customer has exactly one assignment | True |
| Cluster sizes sum to customer count | True |
| Profile means use original unscaled features | True |
| Exactly one business name per cluster | True |
| Exactly one concrete action per cluster | True |
| PCA fitted on all four standardised features | True |
| All four explained-variance ratios reported | True |
| Explained-variance ratios sum to 1 within 1e-6 | True |
| 95% component count is correct | True |
| Centroids transformed through fitted PCA | True |
| Exactly two PCA limitation sentences | True |
| Task 1 report content remains intact | True |
| Part A and Part B artefacts unchanged | True |
| Part C Task 3 not started | True |
<!-- PARTC_TASK2_END -->
<!-- PARTC_TASK3_START -->
## Part C Task 3: anomaly detection using three methods

### Dataset preparation

`data/train.csv` and `data/test.csv` were combined into `11960` cleaned orders. The source files contain `9568` and `2392` rows respectively, have disjoint unique `order_id` values, and were not modified. Numeric missing values were imputed in a working copy using the median of each numeric column calculated from the combined orders. `anomaly_truth.csv` was not used as a feature.

| Preparation check | Value |
|---|---|
| Training rows | 9568 |
| Test rows | 2392 |
| Combined rows | 11960 |
| Combined order IDs unique | True |
| Numeric columns imputed | 13 |
| Remaining numeric missing values | 0 |

### Method 1: z-score rule

Using only `order_value_inr`, the population z-score was calculated as `(value - mean) / standard_deviation`, with mean `1019.227759197324` and standard deviation `2721.371323751646` after combined-data median imputation. An order was flagged when `abs(z_score) > 3`.

Z-score flagged count: **120**.

### Method 2: IQR rule

Using only `order_value_inr`, Q1 is `405.000000000000`, Q3 is `1064.000000000000`, and IQR is `659.000000000000`. The lower fence is `Q1 - 1.5 * IQR = -583.500000000000` and the upper fence is `Q3 + 1.5 * IQR = 2052.500000000000`. Values outside these fences were flagged.

IQR flagged count: **156**.

### Method 3: Isolation Forest

Isolation Forest was fitted on exactly `['items', 'order_value_inr', 'distance_km', 'prep_time_min', 'rider_load']` after combined-data median imputation, with `contamination=0.01` and `random_state=42`. The estimator's `-1` predictions were converted to Boolean anomaly flags.

Isolation Forest flagged count: **120**.

### Ground-truth alignment and evaluation

`anomaly_truth.csv` was inspected and contains one unique `order_id` column with `120` ground-truth anomalous orders. Predictions were aligned by `order_id` membership, not row position; every truth ID was verified to occur exactly once in the combined orders. Ground-truth anomaly IDs were loaded only for scoring after all three methods produced their flags.

| Method | Flagged Count | True Positives | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Z-score | 120 | 120 | 1.000000000000 | 1.000000000000 | 1.000000000000 |
| IQR | 156 | 120 | 0.769230769231 | 1.000000000000 | 0.869565217391 |
| Isolation Forest | 120 | 117 | 0.975000000000 | 0.975000000000 | 0.975000000000 |

The z-score and IQR methods are univariate rules focused on unusually large or small order values, so they are simple and auditable but cannot detect multivariate abnormal baskets. Isolation Forest uses five order-level numeric behaviours and can capture combinations of unusual values, but its flagged set is controlled by the 1% contamination setting.

### Task 3 verification

| Check | Result |
|---|---|
| Train and test combined correctly | True |
| No duplicate order identifiers | True |
| Original source datasets unchanged | True |
| Combined-data numeric medians used | True |
| Z-score uses only order_value_inr and threshold 3 | True |
| IQR uses the 1.5 multiplier | True |
| Isolation Forest uses exactly five required features | True |
| Isolation Forest contamination=0.01 and random_state=42 | True |
| Truth file used only for scoring | True |
| Order IDs align correctly | True |
| All methods have flagged count and five metrics | True |
| Task 1 and Task 2 report sections remain intact | True |
| Part A and Part B artefacts unchanged | True |
| Task 4 not started | True |
<!-- PARTC_TASK3_END -->
<!-- PARTC_TASK4_START -->
## Part C Task 4: Isolation Forest sensitivity analysis and limits

### Sensitivity configuration

The same combined 11,960 cleaned orders, combined-data numeric medians, five Isolation Forest features and `order_id` ground-truth alignment from Task 3 were reused without modification. The three runs used `contamination` values `[0.005, 0.01, 0.02]`, all with `random_state=42`. `anomaly_truth.csv` was used only for scoring and never as a model feature.

Required Isolation Forest features: `['items', 'order_value_inr', 'distance_km', 'prep_time_min', 'rider_load']`.

### Sensitivity comparison

| Contamination | Flagged Count | True Positives | Precision | Recall | F1 |
|---|---|---|---|---|---|
| 0.005 | 60 | 60 | 1.000000000000 | 0.500000000000 | 0.666666666667 |
| 0.010 | 120 | 117 | 0.975000000000 | 0.975000000000 | 0.975000000000 |
| 0.020 | 240 | 120 | 0.500000000000 | 1.000000000000 | 0.666666666667 |

Increasing contamination from 0.005 to 0.02 increases the number of orders flagged, as expected. The lower setting is more conservative and can miss anomalies, while the higher setting increases coverage but introduces more false positives; the observed precision/recall trade-off is shown in the table.

### Comparison with Task 3 methods

| Method | Flagged Count | True Positives | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Z-score | 120 | 120 | 1.000000000000 | 1.000000000000 | 1.000000000000 |
| IQR | 156 | 120 | 0.769230769231 | 1.000000000000 | 0.869565217391 |
| Isolation Forest (0.010) | 120 | 117 | 0.975000000000 | 0.975000000000 | 0.975000000000 |

Task 3's contamination 0.01 result is unchanged: 120 flagged, 117 true positives, precision 0.975000, recall 0.975000 and F1 0.975000. The z-score and IQR results are also unchanged.

### Z-score limits and deployment recommendation

Part A reports `order_value_inr` skewness of `10.448031` before log transformation. This strong skew means a z-score rule can fail when extreme values mask the mean and standard deviation, even though the z-score achieved perfect measured results on this truth set.

Deploy the z-score rule for this dataset: it flags 120 orders and achieves precision 1.000, recall 1.000 and F1 1.000, exceeding Isolation Forest at 0.01 (0.975/0.975/0.975) and IQR (0.769/1.000/0.870). However, the order_value_inr skewness is 10.448031, so strong skew is present and extreme values can mask the mean and standard deviation, making z-scores unreliable under distribution change. Here the z-score still matches all 120 truth anomalies, so it is the best measured choice; monitor skew and revalidate if the order-value distribution shifts.

Recommendation word count: `81`.

### Task 4 verification

| Check | Result |
|---|---|
| Exactly three contamination values evaluated | True |
| Values are 0.005, 0.01 and 0.02 | True |
| random_state=42 for all runs | True |
| Exactly five required features used | True |
| Same combined cleaned orders used | True |
| Same imputation and truth order_id alignment used | True |
| All metrics independently recomputed | True |
| Task 3 contamination=0.01 results match | True |
| Exactly three sensitivity-table rows present | True |
| Recommendation is no more than 120 words | True |
| Recommendation supported by reported metrics | True |
| Z-score limits and actual skewness discussed | True |
| Tasks 1–3 report content remains intact | True |
| Part A and Part B artefacts unchanged | True |
| Task 5 not started | True |
<!-- PARTC_TASK4_END -->
<!-- PARTC_TASK5_START -->
## Part C Task 5: item-based collaborative filtering

### Interaction matrix and split

`data/interactions.csv` contains `19694` ratings from `2996` observed users across `80` restaurants. The user-restaurant matrix therefore has `239680` cells; `19694` are rated, giving density `0.082167890521` and sparsity `0.917832109479` (91.783211%). There are no duplicate user-restaurant pairs.

| Quantity | Value |
|---|---|
| Ratings | 19694 |
| Users | 2996 |
| Restaurants | 80 |
| Matrix cells | 239680 |
| Sparsity | 0.917832109479 |
| Training ratings | 15755 |
| Held-out ratings | 3939 |
| Split | 20%, random_state=42 |

The held-out split was created with `train_test_split(interactions, test_size=0.20, random_state=42)`. User means and item similarities were fitted using the 15,755 training ratings only.

### Model and prediction rule

The training user-restaurant matrix contains mean-centred ratings, where each user's mean is calculated from that user's training ratings. Unrated entries are filled with zero before computing item-item cosine similarity between restaurant columns. For a target restaurant, only positively similar restaurants rated by the user are eligible; at most 10 are kept, sorted by descending similarity with smaller `restaurant_id` breaking ties. The prediction is the user's mean plus the similarity-weighted centred-rating sum divided by the sum of absolute similarities. No positive neighbour falls back to the user's mean, and a user absent from training falls back to the global training mean.

### Held-out RMSE

| Predictor | RMSE |
|---|---|
| Global training mean | 1.175104761817 |
| Item-based collaborative filtering | 1.005450194171 |

The item-based RMSE `1.005450194171` is lower than the global-mean RMSE `1.175104761817`. With sparsity of `91.783211%`, most user-restaurant cells are unrated, so a global mean ignores the available item co-rating structure; the centred similarity model can use the smaller set of observed ratings when positive neighbours exist.

### Final top-five recommendations

The recommender was refit on all 19,694 ratings for final lists. Restaurants already rated by each user anywhere in the full file were excluded. Predictions were sorted by predicted rating rounded to six decimals in descending order, then by smaller `restaurant_id`.

| User | Rank | Restaurant | Predicted rating |
|---|---|---|---|
| 1 | 1 | 71 | 2.469076 |
| 1 | 2 | 58 | 2.343936 |
| 1 | 3 | 56 | 2.288605 |
| 1 | 4 | 46 | 2.282392 |
| 1 | 5 | 6 | 2.278685 |
| 2 | 1 | 42 | 4.781524 |
| 2 | 2 | 68 | 4.723649 |
| 2 | 3 | 10 | 4.698831 |
| 2 | 4 | 8 | 4.680101 |
| 2 | 5 | 59 | 4.644614 |
| 3 | 1 | 1 | 4.000000 |
| 3 | 2 | 11 | 4.000000 |
| 3 | 3 | 12 | 4.000000 |
| 3 | 4 | 13 | 4.000000 |
| 3 | 5 | 14 | 4.000000 |

### Task 5 verification

| Check | Result |
|---|---|
| Split reproducible with random_state=42 | True |
| Evaluation fit uses training ratings only | True |
| Unrated matrix entries count as zero | True |
| Global and item RMSE independently calculated | True |
| Item RMSE is lower than global RMSE | True |
| All recommendations are unrated by their users | True |
| Exact rounding and tie-breaking applied | True |
| Reference recommendation lists match | True |
| User 3 recommendations all equal 4.0 | True |
| Task 1–4 report sections remain intact | True |
| Part A and Part B artefacts unchanged | True |
| Part D not started | True |
<!-- PARTC_TASK5_END -->

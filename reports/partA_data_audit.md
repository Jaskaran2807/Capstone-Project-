# Part A Data Audit

Cleaning-step log produced by `src.cleaning.clean_orders`.

Missing cells are the total missing values across `distance_km`, `prep_time_min`, `rider_load` and `weather`.

Later Part A steps append outlier and imputation rows to this table.

| Stage | Row count | Missing cells |
|---|---:|---:|
| Raw input | 12400 | 1245 |
| After step 1: remove exact duplicates | 12000 | 1200 |
| After step 2: standardise strings | 12000 | 1440 |
| After step 3: correct data types | 12000 | 1440 |
| After step 4: remove impossible values | 11960 | 1437 |
| After step 5a: train.csv (outlier flags: 123) | 9568 | 1134 |
| After step 5a: test.csv (outlier flags: 33) | 2392 | 303 |
| After step 5b: train_imputed.csv | 9568 | 0 |
| After step 5b: test_imputed.csv | 2392 | 0 |

<!-- TASK6_START -->
## Task 6: merged training analysis

Source: `data/train_imputed.csv` left joined to `data/restaurants.csv` on `restaurant_id`, then left joined to `data/customers.csv` on `customer_id` with `customers.city` dropped first.

Assertions passed: zero `left_only` rows in `_merge_restaurant` and `_merge_customer`; one `city` column; row count unchanged.

### Mean delivery time, order count and cancellation rate by city and weather

| city | weather | mean_delivery_time_min | order_count | cancellation_rate |
|---|---|---|---|---|
| Bengaluru | clear | 51.785014 | 1408 | 0.058949 |
| Bengaluru | heavy_rain | 65.037500 | 144 | 0.145833 |
| Bengaluru | rain | 58.225182 | 413 | 0.055690 |
| Delhi | clear | 51.334475 | 1314 | 0.054795 |
| Delhi | heavy_rain | 64.551701 | 147 | 0.149660 |
| Delhi | rain | 56.299221 | 385 | 0.041558 |
| Hyderabad | clear | 51.382037 | 1247 | 0.058540 |
| Hyderabad | heavy_rain | 66.357018 | 114 | 0.149123 |
| Hyderabad | rain | 57.284527 | 349 | 0.063037 |
| Mumbai | clear | 52.021226 | 1484 | 0.067385 |
| Mumbai | heavy_rain | 64.601667 | 180 | 0.127778 |
| Mumbai | rain | 57.391183 | 431 | 0.058005 |
| Pune | clear | 51.705652 | 1380 | 0.053623 |
| Pune | heavy_rain | 67.447712 | 153 | 0.176471 |
| Pune | rain | 57.351790 | 419 | 0.066826 |

### Percentage of orders with `delivery_time_min` above 60 by city

| city | orders_above_60 | total_orders | pct_delivery_time_above_60 |
|---|---|---|---|
| Bengaluru | 599 | 1965 | 30.483461 |
| Delhi | 542 | 1846 | 29.360780 |
| Hyderabad | 484 | 1710 | 28.304094 |
| Mumbai | 636 | 2095 | 30.357995 |
| Pune | 581 | 1952 | 29.764344 |

Saved tables: `reports/partA_delivery_by_city_weather.csv` and `reports/partA_late_orders_by_city.csv`.
<!-- TASK6_END -->

<!-- TASK7_START -->
## Task 7: NumPy verification of the pandas tables

Methodology: loaded the same `data/train_imputed.csv` used in Task 5, then converted `delivery_time_min`, `city` and `weather` with `.to_numpy()`. No Python loop iterated over orders. A `(orders, cities)` Boolean mask plus `delivery_time_min > 60` and `sum(axis=0)` produced the per-city percentages. A `(orders, cities, weather values)` Boolean mask plus `sum(axis=0)` produced the 5 x 3 mean-delivery-time matrix. Both NumPy results were aligned by city and weather label with the Task 6 pandas tables and asserted to agree within `1e-6`.

### NumPy vs pandas: percentage of orders with delivery time above 60

| city | numpy_percentage | pandas_percentage | absolute_difference |
|---|---:|---:|---:|
| Bengaluru | 30.483460559796 | 30.483460559796 | 0.000000000000 |
| Delhi | 29.360780065005 | 29.360780065005 | 0.000000000000 |
| Hyderabad | 28.304093567251 | 28.304093567251 | 0.000000000000 |
| Mumbai | 30.357995226730 | 30.357995226730 | 0.000000000000 |
| Pune | 29.764344262295 | 29.764344262295 | 0.000000000000 |

Maximum absolute difference: 0.000000000000

### NumPy 5 x 3 matrix: mean delivery time by city and weather

Rows are cities and columns are weather values.

| city | clear | heavy_rain | rain |
|---|---:|---:|---:|
| Bengaluru | 51.785014204545 | 65.037500000000 | 58.225181598063 |
| Delhi | 51.334474885845 | 64.551700680272 | 56.299220779221 |
| Hyderabad | 51.382036888532 | 66.357017543860 | 57.284527220630 |
| Mumbai | 52.021226415094 | 64.601666666667 | 57.391183294664 |
| Pune | 51.705652173913 | 67.447712418301 | 57.351789976134 |

Maximum absolute difference vs pandas: 0.000000000000

Both assertions passed with tolerance 1e-06.
<!-- TASK7_END -->

<!-- TASK8_START -->
## Task 8: exploratory data analysis

Skewness and correlations were calculated only from `data/train_imputed.csv`. The log transform is the natural logarithm. Correlations are Pearson coefficients from numeric columns in the imputed training set, ranked by absolute coefficient with the target excluded. Defect counts come from `data/orders.csv`, because the raw defects were corrected before the imputed training file was created.

### Skewness before and after log transformation

| variable | skewness_before_log | skewness_after_log |
|---|---:|---:|
| delivery_time_min | 0.750968 | -0.082888 |
| order_value_inr | 10.448031 | 0.672373 |

### Three features most correlated with delivery time

| rank | feature | correlation_with_delivery_time_min |
|---:|---|---:|
| 1 | distance_km | 0.786601 |
| 2 | prep_time_min | 0.363394 |
| 3 | rider_load | 0.182722 |

### Data-quality table

| Dimension | Concrete defect found | Affected rows | Cleaning step that corrected it |
|---|---|---:|---|
| Accuracy | Impossible item counts (items = 0: 25 rows) and negative distances (distance_km < 0: 15 rows) | 40 | Step 4: remove impossible values. |
| Completeness | Missing values in audited columns (1210 rows) and weather encoded as text NA (246 rows) | 1432 | Step 2 converts text NA to a real missing value; Task 5 imputes the remaining missing values. |
| Consistency | Two date formats (day-first: 2484 rows), city case/spelling variants (1481 rows), and order values stored as text (1254 rows) | 4574 | Step 2 strips/title-cases city names and maps Bangalore to Bengaluru; Step 3 parses both date formats and converts order values to float. |
| Timeliness | No timestamp outside 2026-01-01 00:00 to 2026-04-30 23:59 and none in the future (0 unparsed, 0 outside window) | 0 | Step 3 parses the dates; Task 4 assertion verifies the stated window. None found, 0 rows is the valid result. |

Affected rows are unique rows matching at least one defect in that dimension, so the listed defect breakdowns may overlap.
<!-- TASK8_END -->

<!-- TASK9_START -->
## Task 9: hypothesis tests and confidence interval

All tests use only `data/train_imputed.csv`. Random weather samples use seed 42. Every test uses significance level 0.05.

### Test summaries

| test | H0 | H1 | test_statistic | p_value | alpha | decision |
|---|---|---|---|---|---|---|
| Shapiro-Wilk (500 clear sample) | Clear-weather sample is drawn from a normal distribution. | Clear-weather sample is not drawn from a normal distribution. | 0.967385 | 4.258297e-09 | 0.050000 | Reject H0: the clear-weather sample is not normal. |
| Shapiro-Wilk (500 rain sample) | Rain-weather sample is drawn from a normal distribution. | Rain-weather sample is not drawn from a normal distribution. | 0.976307 | 3.023560e-07 | 0.050000 | Reject H0: the rain-weather sample is not normal. |
| Mann-Whitney U test | Clear- and rain-weather delivery-time distributions are the same. | Clear- and rain-weather delivery-time distributions differ. | 84473.500000 | 7.029904e-19 | 0.050000 | Reject H0: rain-weather orders have significantly longer delivery times than clear-weather orders in this sample. |
| Kruskal-Wallis H test | Delivery-time distributions are the same across all five cities. | At least one city has a different delivery-time distribution. | 4.865786 | 0.301348 | 0.050000 | Fail to reject H0: there is no statistically significant evidence that delivery-time performance differs across the five cities. |
| Chi-square test of independence | payment_mode and cancelled are independent. | payment_mode and cancelled are associated. | 191.896443 | 2.376491e-41 | 0.050000 | Reject H0: cancellation is associated with payment mode in this data; this helps target operational checks but does not prove causation. |

### Weather comparison details

Shapiro-Wilk result: clear W=0.967385, p=4.258297e-09; rain W=0.976307, p=3.023560e-07. Because both samples look normal: False, the selected test was Mann-Whitney U test.

Clear sample mean: 51.170600 minutes; rain sample mean: 58.925000 minutes.

### City comparison details

At least one Shapiro-Wilk test rejected normality, so the non-parametric Kruskal-Wallis test was used instead of ANOVA.

| city | mean_delivery_time_min |
|---|---:|
| Bengaluru | 54.109771 |
| Delhi | 53.422427 |
| Hyderabad | 53.585029 |
| Mumbai | 54.206874 |
| Pune | 54.151486 |

### Chi-square frequency tables

Observed frequencies:

| payment_mode | 0 | 1 |
|---|---|---|
| card | 1821.000000 | 99.000000 |
| cod | 1609.000000 | 254.000000 |
| upi | 4648.000000 | 238.000000 |
| wallet | 864.000000 | 35.000000 |

Expected frequencies under independence:

| payment_mode | 0 | 1 |
|---|---|---|
| card | 1794.381271 | 125.618729 |
| cod | 1741.110577 | 121.889423 |
| upi | 4566.326505 | 319.673495 |
| wallet | 840.181647 | 58.818353 |

Degrees of freedom: 3.

A significant association does not prove that payment mode causes cancellation because other factors, such as rider load, distance or customer behaviour, may influence both variables.

### 95% confidence interval for mean delivery time

| mean (x-bar) | s | n | 1.96 x s / sqrt(n) | lower | upper |
|---:|---:|---:|---:|---:|---:|
| 53.913148 | 14.626075 | 9568 | 0.293071 | 53.620077 | 54.206219 |

If we repeatedly drew samples of this size and built intervals this way, about 95% of those intervals would contain the true mean delivery time; this interval is a plausible range for that population mean.

For test 1, a Type I error would mean concluding that clear- and rain-weather delivery times differ when they truly do not.

For test 1, a Type II error would mean failing to detect a real difference between clear- and rain-weather delivery times.
<!-- TASK9_END -->

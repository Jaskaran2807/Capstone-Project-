# Model card: ETA pipeline

## Intended use

Estimate delivery time in minutes for an order at order time. The output
supports operational planning and customer communication; it is not a
guarantee, a worker-performance score, or a basis for punitive action.

## Training data and method

The saved pipeline was trained on `data/train.csv` using the canonical
`src.features.build_features` transformation. `data/test.csv` is used here
only for the fixed evaluation below, not for fitting or model selection.

## Metrics

Overall test RMSE is **5.967371 minutes** and MAE is **4.610441 minutes**.

| City | N | RMSE | MAE |
|---|---:|---:|---:|
| Bengaluru | 445 | 5.999528 | 4.712262 |
| Delhi | 466 | 6.218222 | 4.556735 |
| Hyderabad | 449 | 5.855565 | 4.533280 |
| Mumbai | 549 | 5.797056 | 4.563496 |
| Pune | 483 | 5.984320 | 4.693536 |

## Limitations and ethical considerations

Performance is measured on one held-out dataset and can change with season,
weather, restaurant mix or missing inputs. The model should show an estimate
and appropriate uncertainty messaging rather than promise an exact arrival
time. City-level metrics should be monitored for unequal service quality, and
ETA must not be used to penalize riders, restaurants or customers.

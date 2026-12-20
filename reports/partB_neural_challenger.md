<!-- STAGE3_TASK17_START -->
## Stage 3 Task 17: define the neural network

### Stage 3 objective

Define, but do not train, the PyTorch neural-network challenger for cancellation risk. This task uses the saved Stage 2 fitted preprocessing and the same Part A training and test files. No loss function, optimiser, training loop, scheduler, early stopping, validation split or hyperparameter tuning has been implemented.

### PyTorch environment

| Item | Value |
|---|---|
| Python | 3.14.3 |
| PyTorch | 2.15.0+cpu |
| CUDA available | False |
| CPU threads | 4 |

### Reused Stage 2 preprocessing

The artefact `models/cancel_pipeline.joblib` was loaded unchanged. Its first step is `FunctionTransformer(build_features, kw_args={'freq_counts': ...})` with a 240-entry restaurant-frequency dictionary computed from `data/train.csv` only. The fitted `ColumnTransformer` was reused with median imputation plus standard scaling for numeric inputs and constant `'missing'` imputation plus one-hot encoding with `drop='first'` and `handle_unknown='ignore'` for categorical inputs. Neither the training nor test matrix was refitted; both were produced only by calling `transform` on the loaded feature and preprocessing steps. Sparse output would be converted to a dense NumPy array if present. `refund_issued` and `delivery_time_min` remain excluded.

Actual transformed training shape: `9568` rows × `33` columns. Actual transformed test shape: `2392` rows × `33` columns. All transformed values are finite.

Transformed feature names, in model-input order:

```text
items, order_value_inr, distance_km, hour, hour_sin, hour_cos, peak_hour, restaurant_freq, distance_rain, distance_heavy_rain, rating, avg_prep_min, price_tier, promo_used, city_Delhi, city_Hyderabad, city_Mumbai, city_Pune, weather_heavy_rain, weather_missing, weather_rain, payment_mode_cod, payment_mode_upi, payment_mode_wallet, cuisine_Chinese, cuisine_Desserts, cuisine_North Indian, cuisine_Pizza, cuisine_South Indian, distance_bin_10-15, distance_bin_15+, distance_bin_5-10, distance_bin_missing
```

### Network architecture

- Input: `33` features, taken from the actual transformed training matrix shape.
- Hidden 1: `Linear(33, 64)` -> `BatchNorm1d(64)` -> `ReLU`.
- Hidden 2: `Linear(64, 32)` -> `BatchNorm1d(32)` -> `ReLU`.
- Output: `Linear(32, 1)`, with no BatchNorm and no ReLU after it.

Runtime-recorded forward order: `fc1 -> bn1 -> relu1 -> fc2 -> bn2 -> relu2 -> output`.

### He / Kaiming initialisation

Every Linear layer was initialised with `nn.init.kaiming_normal_(weight, a=0.0, mode='fan_in', nonlinearity='relu')` and zero biases. This is the He normal variant matched to the ReLU hidden activations and is applied consistently to all three Linear layers. A construction-time spy observed `3` Kaiming calls on exactly `3` Linear weight tensors.

### Parameter count

Linear 1: (33 × 64) + 64 = 2176; Linear 2: (64 × 32) + 32 = 2080; Linear 3: (32 × 1) + 1 = 33; BatchNorm1: 64 + 64 = 128; BatchNorm2: 32 + 32 = 64. Manual total = 2176 + 2080 + 33 + 128 + 64 = 4481.

ASCII equivalent: `(33*64+64) + (64*32+32) + (32*1+1) + (64+64) + (32+32) = 4481`.

BatchNorm running means and running variances are buffers, not trainable parameters, so they are not counted.

| Component | Formula | Trainable parameters |
|---|---|---|
| Input -> 64 Linear | (33 × 64) + 64 | 2176 |
| 64 -> 32 Linear | (64 × 32) + 32 | 2080 |
| 32 -> 1 Linear | (32 × 1) + 1 | 33 |
| BatchNorm1d(64) scale + shift | 64 + 64 | 128 |
| BatchNorm1d(32) scale + shift | 32 + 32 | 64 |
| Manual total | sum of the five rows | 4481 |
| PyTorch sum(p.numel() for p in model.parameters()) | actual registered Parameters | 4481 |

PyTorch parameter count: `4481`. Manual parameter count: `4481`. Equality assertion `manual == torch_count`: `True`.

### No training performed

Task 17 only defines and inspects the network. No binary cross-entropy loss, Adam optimiser, DataLoader, training loop, scheduler or early stopping is present, and no hyperparameter tuning was performed. Task 18 has not been started.

### Verification

| Check | Result |
|---|---|
| Model subclasses nn.Module | True |
| Input dimension equals transformed Stage 2 feature count | True |
| Hidden dimensions exactly 64 and 32 | True |
| BatchNorm before ReLU in both hidden layers | True |
| Output layer has no BatchNorm or ReLU after it | True |
| Every Linear layer uses Kaiming initialisation | True |
| Manual parameter count equals PyTorch count exactly | True |
| Training and test transformations use fitted Stage 2 preprocessing | True |
| Transformed arrays are dense and finite | True |
| refund_issued and delivery_time_min are excluded | True |
| Stage 2 pipeline and threshold preserved | True |
| No training or tuning implemented | True |
| Previous Parts A, Stage 1 and Stage 2 outputs remain intact | True |
| Task 18 not started | True |
<!-- STAGE3_TASK17_END -->
<!-- STAGE3_TASK18_START -->
## Stage 3 Task 18: binary cross-entropy, positive weighting and Adam

### Loss function

The selected loss is `torch.nn.BCEWithLogitsLoss`. The Task 17 output layer produces one raw logit per order (`Linear(32, 1)`, `out_features=1`) and those logits are passed directly to the loss. No sigmoid is applied before the loss. `BCEWithLogitsLoss` combines the sigmoid and binary cross-entropy calculation internally in a numerically stable implementation. The positive class remains `cancelled=1`.

### Positive-class weighting

The imbalance weight was computed only from `data/train.csv` labels as `(y_train == 0).sum() / (y_train == 1).sum()`. Test labels were not read or used.

| Item | Value |
|---|---|
| Negative training count (`cancelled=0`) | 8942 |
| Positive training count (`cancelled=1`) | 626 |
| Exact pos_weight | 14.284345047923322 |
| Tensor device | cpu |
| Tensor dtype | torch.float32 |
| Loss configuration | BCEWithLogitsLoss(pos_weight=tensor(14.284344673156738)) |

### Adam optimiser

The optimiser is `Adam` constructed as `torch.optim.Adam(model.parameters(), lr=0.001)`. It uses all 4481 parameters of the unchanged Task 17 model. Verified learning rate: `0.001`.

### Basic numerical loss and gradient verification

A small synthetic logit/label pair was used only to verify loss behaviour. This is not model training: gradients were computed with respect to the synthetic logits, not the Task 17 model parameters. The independent expected loss uses `F.logsigmoid`, which is mathematically equivalent to log(sigmoid) without applying sigmoid to the criterion input.

| Numerical check | Value / result |
|---|---|
| Synthetic logits | [2.0, -1.0, 0.5, -0.5] |
| Synthetic binary labels | [1, 0, 1, 0] |
| Weighted BCEWithLogitsLoss | 2.343075275421 |
| Independent log-sigmoid expected loss | 2.343075275421 |
| Unweighted BCEWithLogitsLoss | 0.347085952759 |
| Weighted loss finite scalar | True |
| Matches independent weighted formula | True |
| Differs from unweighted loss | True |
| All-positive weighted / unweighted ratio | 14.284344673157 |
| Ratio equals pos_weight | True |
| Gradient shape | (4,) |
| Gradients finite | True |
| Gradient matches weighted BCE derivative | True |

### No training performed

Task 18 configures BCE loss, positive-class weighting and Adam only. The full training loop has not yet been implemented: no DataLoader, validation split, mini-batch training, forward/backward pass on the model for optimisation, optimizer.step(), scheduler or early stopping was executed. Task 19 has not been started.

### Verification

| Check | Result |
|---|---|
| BCEWithLogitsLoss is used | True |
| Raw logits are passed to the loss | True |
| Positive-class weight uses training labels only | True |
| pos_weight equals negative_count / positive_count | True |
| Correct positive class is cancelled=1 | True |
| pos_weight tensor dtype and device are compatible | True |
| Adam uses the existing model parameters | True |
| Learning rate is 0.001 | True |
| Loss is finite | True |
| Backpropagation produces finite gradients | True |
| Positive weighting applied correctly | True |
| Output layer produces one logit per order | True |
| Task 17 architecture and parameter count unchanged | True |
| No training, DataLoader, split, scheduler or early stopping | True |
| Previous Parts A, Stage 1 and Stage 2 outputs remain intact | True |
| Task 19 not started | True |
<!-- STAGE3_TASK18_END -->
<!-- STAGE3_TASK19_START -->
## Stage 3 Task 19: mini-batch training loop

### Reused preprocessing and data

The fitted Stage 2 artefact `models/cancel_pipeline.joblib` was loaded unchanged. Only its fitted `features` and `preprocess` steps were used with `transform`; no preprocessor was fitted again. The 240-entry restaurant-frequency dictionary was computed from `data/train.csv` only. The leak-free final columns were preserved, and `refund_issued` and `delivery_time_min` remained excluded. Training and test features were converted to dense NumPy arrays and checked as finite. The original Part A test set was transformed only for this verification and was not used for training, validation or model selection.

| Item | Value |
|---|---|
| Transformed training matrix | (9568, 33) |
| Transformed test matrix | (2392, 33) |
| Input features | 33 |
| Trainable parameters | 4481 |
| PyTorch | 2.15.0+cpu |
| Device | cpu |

### Stratified validation split

The split used only the original Part A training data: `train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)`. Positive-class proportion difference between neural training and validation: 0.000148; reasonably preserved: True.

| Split | Samples | Positive (cancelled=1) | Negative (cancelled=0) | Positive fraction |
|---|---|---|---|---|
| Neural training (80%) | 7654 | 501 | 7153 | 0.065456 |
| Neural validation (20%) | 1914 | 125 | 1789 | 0.065308 |
| Original Part A training | 9568 | 626 | 8942 | 0.065426 |

### DataLoaders

| DataLoader | batch_size | Shuffle | Sampler verified | Batches | Samples |
|---|---|---|---|---|---|
| Training | 256 | True | RandomSampler | 30 | 7654 |
| Validation | 256 | False | SequentialSampler | 8 | 1914 |

Training shuffle uses `RandomSampler` with generator seed 42; validation uses `SequentialSampler`.

### Training loop

The reusable `train_one_epoch` function puts the model in training mode and performs the five required steps for every batch in exactly this order:

```python
optimizer.zero_grad()
logits = model(features)
loss = criterion(logits, labels)
loss.backward()
optimizer.step()
```

Raw logits are passed directly to `torch.nn.BCEWithLogitsLoss`; no sigmoid is applied before the loss. The positive class remains `cancelled=1`, and the positive-class weight is recalculated only from neural training labels: `(y_train_nn == 0).sum() / (y_train_nn == 1).sum()` = `14.27744510978044`. The tensor value passed to the loss is `14.277444839477539` with dtype `torch.float32` on `cpu`. The optimiser is `torch.optim.Adam(model.parameters(), lr=0.001)` and uses all model parameters. The architecture and Kaiming initialisation were not changed.

### Validation evaluation

The reusable `evaluate_validation` function calls `model.eval()` and runs validation inside `with torch.no_grad():`. It computes weighted validation loss from raw logits, converts output logits to probabilities with `torch.sigmoid`, and calculates precision-recall AUC with `sklearn.metrics.average_precision_score` using the positive-class probabilities. `run_training` restores training mode with `model.train()` before the next epoch. Validation parameter gradients were unchanged: True.

### One-epoch smoke test

The functions above were executed for exactly one epoch as a controlled smoke test. This is not the final trained neural challenger. No checkpoint was saved, no Part A test data was used, no scheduler or early stopping was implemented, and the Task 20 comparison against the Stage 2 model was not started.

| Smoke-test metric | Value |
|---|---|
| Epochs executed | 1 |
| Training loss | 1.273596554348 |
| Validation loss | 1.146606217108 |
| Validation PR-AUC | 0.236057425974 |
| Training loss finite | True |
| Validation loss finite | True |
| Validation probabilities finite | True |
| Validation probabilities in [0, 1] | True |
| Validation PR-AUC finite | True |
| Validation parameter gradients unchanged | True |

### Scope reserved for Task 20

The learning-rate scheduler, early stopping with patience 8, the 60-epoch cap, per-epoch report table, and final `models/cancel_mlp.pt` checkpoint are explicitly reserved for Task 20 and have not been implemented.

### Verification

| Check | Result |
|---|---|
| Validation split uses test_size=0.20, random_state=42 and stratify=y | True |
| Original Part A test set not used for validation or model selection | True |
| Training DataLoader uses batch_size=256 and shuffle=True | True |
| Validation DataLoader uses batch_size=256 and shuffle=False | True |
| Training loop executes all five steps in required order | True |
| BCEWithLogitsLoss receives raw logits | True |
| Positive-class weight based only on neural training labels | True |
| Validation evaluation runs under torch.no_grad() | True |
| Validation probabilities use sigmoid and are finite | True |
| Validation PR-AUC uses average_precision_score | True |
| Training and validation losses are finite | True |
| Task 17 parameter count remains 4481 | True |
| Tasks 17–18 report sections remain intact | True |
| Stage 1, Stage 2 and Part A outputs remain unchanged | True |
| Task 20 scheduler and early stopping not implemented | True |

Static AST verification passed: True.
<!-- STAGE3_TASK19_END -->
<!-- STAGE3_TASK20_START -->
## Stage 3 Task 20: scheduler, early stopping and full training

### Scheduler configuration

`torch.optim.lr_scheduler.ReduceLROnPlateau` monitors validation PR-AUC with `mode="max"`, `factor=0.5`, and scheduler patience `3`. It is stepped after validation evaluation with the current validation PR-AUC. When validation PR-AUC stops improving for the scheduler patience, the learning rate is reduced by the factor. The recorded learning rate is read from `optimizer.param_groups[0]["lr"]` after each scheduler update.

### Early stopping configuration

Early stopping monitors validation PR-AUC, where higher is better, with patience `8`. The maximum epoch cap is `60`. The best model state is copied and saved whenever validation PR-AUC improves; after training, the best state is restored.

### Full training data and model

The fitted Stage 2 preprocessing, Task 17 architecture, Task 18 weighted BCEWithLogitsLoss and Adam optimiser, and Task 19 stratified DataLoaders were reused. The Part A test set was transformed only to verify finite preprocessing output; its labels were never loaded or used for training, scheduling, early stopping or checkpoint selection.

| Item | Value |
|---|---|
| Training samples | 7654 |
| Validation samples | 1914 |
| Batch size | 256 |
| Input features | 33 |
| Trainable parameters | 4481 |
| Positive training labels | 501 |
| Negative training labels | 7153 |
| Positive-class weight | 14.277445109780439 |

### Epoch history

| Epoch | Training Loss | Validation Loss | Validation PR-AUC | Learning Rate | Best Epoch | Early Stopping Counter |
|---|---|---|---|---|---|---|
| 1 | 1.273596554348 | 1.146606217108 | 0.236057425974 | 0.001 | 1 | 0 |
| 2 | 1.165449598703 | 1.107920820187 | 0.279163696486 | 0.001 | 2 | 0 |
| 3 | 1.119959767319 | 1.087803982767 | 0.290839473299 | 0.001 | 3 | 0 |
| 4 | 1.091838398583 | 1.082757615744 | 0.294752160299 | 0.001 | 4 | 0 |
| 5 | 1.073509651873 | 1.077327914684 | 0.296726605083 | 0.001 | 5 | 0 |
| 6 | 1.050699239148 | 1.075376126086 | 0.299632420288 | 0.001 | 6 | 0 |
| 7 | 1.031702302768 | 1.075531381487 | 0.298037518284 | 0.001 | 6 | 1 |
| 8 | 1.016052517484 | 1.081952607868 | 0.299414090531 | 0.001 | 6 | 2 |
| 9 | 1.000638652430 | 1.083834335473 | 0.295089397303 | 0.001 | 6 | 3 |
| 10 | 0.984166025430 | 1.089814717493 | 0.289496478687 | 0.0005 | 6 | 4 |
| 11 | 0.966288684179 | 1.091291516552 | 0.292460296332 | 0.0005 | 6 | 5 |
| 12 | 0.966482469236 | 1.100306580121 | 0.288986092071 | 0.0005 | 6 | 6 |
| 13 | 0.958364476072 | 1.097038600637 | 0.286504767150 | 0.0005 | 6 | 7 |
| 14 | 0.947611015118 | 1.107892839450 | 0.284985046423 | 0.00025 | 6 | 8 |

Completed epochs: `14`. Best epoch: `6`. Best validation PR-AUC: `0.299632420288`. Training ended by **early stopping**.

### Best checkpoint and reload verification

Best weights were saved to `models/cancel_mlp.pt` using `torch.save(model.state_dict(), "models/cancel_mlp.pt")`. Checkpoint size: `24437` bytes. A fresh Task 17 model loaded the checkpoint and produced validation logits with maximum absolute difference `0` from the restored best in-memory model. Reload assertion (`<= 1e-6`): `True`.

### Task 20 verification

| Check | Result |
|---|---|
| Scheduler monitors validation PR-AUC in max mode | True |
| Early stopping monitors validation PR-AUC | True |
| Early-stopping patience is exactly 8 | True |
| Epoch cap is exactly 60 | True |
| Learning rate recorded every epoch | True |
| Best checkpoint is highest validation PR-AUC | True |
| Checkpoint reload maximum difference <= 1e-6 | True |
| Task 17 parameter count remains 4481 | True |
| Tasks 17–19 report sections remain intact | True |
| Part A, Stage 1 and Stage 2 outputs unchanged | True |
| Part A test data not used for model selection | True |
| Task 21 not started | True |

<!-- STAGE3_TASK20_END -->
<!-- STAGE3_TASK21_START -->
## Stage 3 Task 21: final neural challenger comparison

### Final model identities and thresholds

Stage 2 model: **Stage 2 Logistic Regression (default)**, loaded unchanged from `models/cancel_pipeline.joblib`. Its saved Task 14 threshold is `0.10`, selected from training out-of-fold predictions by minimum business cost. The neural model is the exact Task 17 `CancelRiskNetwork` architecture with 4,481 parameters, loaded from the unchanged best Task 20 checkpoint `models/cancel_mlp.pt`.

The neural threshold was selected without test data from the Task 19/20 stratified validation split using the same 91 thresholds from 0.05 through 0.95, the cost formula `(120 * FN) + (15 * FP)`, and Stage 2's tie-break order: lowest cost, highest recall, highest precision, then lowest threshold. The selected neural validation threshold is `0.71` with validation cost INR 5352.664576802508 per 1,000 orders. Test data was used only for final reporting.

### Test-set comparison

Both models were evaluated on the same untouched `data/test.csv` orders. PR-AUC uses `average_precision_score` on the probability of `cancelled=1`. Precision, recall and cost use the preselected thresholds; no test result was used to select a threshold or model.

| Model | Threshold | PR-AUC | Recall | Precision | Cost per 1,000 orders (INR) |
|---|---|---|---|---|---|
| Stage 2 Logistic Regression (default) | 0.10 | 0.209433016862 | 0.496815286624 | 0.181818181818 | 6164.297658862876 |
| PyTorch neural challenger | 0.71 | 0.196680791989 | 0.280254777070 | 0.241758241758 | 6534.280936454849 |

### Confusion matrices

Rows are actual `[0, 1]` and columns are predicted `[0, 1]`; entries are `[TN, FP; FN, TP]`.

| Model | TN | FP | FN | TP |
|---|---|---|---|---|
| Stage 2 Logistic Regression (default) | 1884 | 351 | 79 | 78 |
| PyTorch neural challenger | 2097 | 138 | 113 | 44 |

### Recommendation

Serve Stage 2 Logistic Regression. Stage 2 Logistic Regression has PR-AUC 0.209433 versus 0.196681 for the neural challenger; Stage 2 Logistic Regression is better on PR-AUC. Recall is higher for Stage 2 Logistic Regression, while precision is higher for the PyTorch neural challenger. Operating cost is lower for Stage 2 Logistic Regression: INR 6164.30 versus INR 6534.28 per 1,000 orders. The logistic model is also more interpretable and easier to audit, whereas the neural network is less transparent despite its greater flexibility. The recommended model therefore offers the stronger measured operational trade-off, not merely the more advanced architecture.

Recommendation word count: `98`.

### Final verification

| Check | Result |
|---|---|
| Both models load successfully | True |
| Neural checkpoint is the Task 20 checkpoint | True |
| Both models use exactly the same test orders | True |
| Both models use fitted Stage 2 preprocessing | True |
| Both probability arrays are finite | True |
| Positive-class probability is cancelled=1 | True |
| PR-AUC uses predicted probabilities | True |
| Precision and recall use preselected thresholds | True |
| Business costs use INR 120 FN and INR 15 FP | True |
| No threshold was selected using test data | True |
| Stage 2 threshold JSON unchanged | True |
| Neural checkpoint unchanged | True |
| Tasks 17–20 report sections remain intact | True |
| Part A, Stage 1 and Stage 2 artefacts remain unchanged | True |
| Recommendation is no more than 150 words | True |
| Task 21 completed without starting Part C | True |
<!-- STAGE3_TASK21_END -->

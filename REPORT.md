# Expected Goals (xG) Prediction: Shallow vs Deeper MLPs vs Logistic Regression

COM4573 Artificial Neural Networks — semester project results.
All numbers come from the scripts in `src/` and the files in `outputs/`. They can be reproduced with the commands in the last section.

## 1. Data

- **Source:** StatsBomb Open Data (public JSON event files).
- **Main dataset:** the complete 2015/16 seasons of the Premier League, La Liga, Serie A and Ligue 1. That is 1,517 matches and 37,487 non-penalty shots, of which 3,568 were goals (9.5%).
- **External test set:** FIFA World Cup 2018 and 2022, UEFA Euro 2020 and 2024, African Cup of Nations 2023 and Copa America 2024. That is 314 matches and 7,508 shots, of which 668 were goals (8.9%).
- **Excluded:** penalties, penalty-shootout shots and 2 shots with invalid locations.
- **Freeze-frame coverage:** every shot has a freeze-frame. The goalkeeper is missing in only 32 league shots, and these have a 34% goal rate. They are kept, with median imputation and a `gk_found` indicator.

### Goal rate by distance and angle (league data)

| Distance | Shots | Goal rate |
|---|---|---|
| 0–6 m | 1,430 | 40.1% |
| 6–12 m | 8,882 | 16.2% |
| 12–18 m | 9,076 | 10.7% |
| 18–25 m | 10,488 | 4.2% |
| >25 m | 7,611 | 1.9% |

The shooting angle (the angle covered by the goal mouth from the shot position) shows the same pattern. The goal rate rises from 3.7% at 0–10° to 40.9% above 60°.

Other features with clear effects:

| Feature | Goal rate |
|---|---|
| Open goal | 72.7% |
| One-on-one | 25.2% |
| No opponent inside the shooting cone | 13.8% |
| One opponent inside the shooting cone | 5.8% |

Full tables and figures are in `outputs/eda/`.

## 2. Method

- **Features:** 43 inputs after one-hot encoding.
  - Base features: location, distance, angle, body part, shot type, technique, play pattern and situation flags.
  - Freeze-frame features: goalkeeper position and distances, nearest opponent, players inside the shooting cone, and the `gk_found` indicator.
  - Never used as features: the outcome, StatsBomb xG, post-shot information, and player or team identities.
- **Preprocessing:** median imputation and standardization for numeric features, and one-hot encoding for categorical features. Everything is fitted on the training split only. No class weights and no oversampling are used.
- **Splits:** five repeated 70/15/15 splits grouped by match (seeds 11, 22, 33, 44, 55). Each split has 1,062 training, 228 validation and 227 test matches. An automatic check confirms that no match appears in two subsets.
- **Models:**

  | Model | Definition | Tuning |
  |---|---|---|
  | Constant | Predicts the training-set goal rate for every shot | None |
  | LogReg | Logistic Regression, L2-penalized | C ∈ {0.001, 0.01, 0.1, 1, 10, 100, 1000} |
  | MLP-A | input → Dense(32, ReLU) → Dense(1, sigmoid) | 20-configuration grid |
  | MLP-B | input → Dense(64, ReLU) → Dense(32, ReLU) → Dense(1, sigmoid) | 20-configuration grid |
  | MLP-C | MLP-B with Dropout(0.3) | 20-configuration grid |

  The MLPs are trained with binary cross-entropy and Adam. Weight decay acts as L2 regularization. Early stopping uses validation log loss, with a patience of 20 epochs.

  All three MLPs have the same tuning budget: a grid of 20 configurations, with learning rate ∈ {0.001, 0.003}, batch size ∈ {256, 1024} and weight decay ∈ {0, 1e-4, 1e-3, 3e-3, 1e-2}. The configuration with the lowest validation log loss is selected.

  An earlier run used a smaller grid (weight decay up to 1e-3, C up to 10), and the selected values often sat at the upper edge. With the wider grid, the new values 3e-3 and 1e-2 are never selected by any MLP in any split, with or without freeze-frame features. So the optimum lies inside the grid, and all MLP predictions are identical to the earlier run. Logistic Regression selects C = 1 or 10 in four splits and C = 1000 (practically no penalty) in one. Its metrics change by less than 0.0001.
- **Reference:** StatsBomb's own xG on the same test shots. It is never used in training or selection.
- **Statistics:**
  - Mean ± standard deviation across the 5 splits.
  - Paired bootstrap at the match level (2,000 resamples) for the differences in log loss and Brier score between models.
  - ECE with 10 equal-mass bins.
  - Calibration slope and intercept from a logistic recalibration of the outcome on logit(p).

## 3. Results

### 3.1 Test metrics (mean ± std over 5 grouped splits, all features)

| Model | Log loss | Brier | Brier skill | ROC-AUC | PR-AUC | ECE | Calib. slope | Σ xG / goals |
|---|---|---|---|---|---|---|---|---|
| Constant | 0.3138 ± 0.0121 | 0.0859 ± 0.0044 | 0 | 0.500 | 0.095 | – | – | 1.01 |
| LogReg | 0.2495 ± 0.0111 | 0.0706 ± 0.0035 | 0.178 ± 0.012 | 0.814 ± 0.009 | 0.397 ± 0.018 | 0.0096 | 1.01 ± 0.04 | 1.00 |
| MLP-A | 0.2492 ± 0.0110 | 0.0707 ± 0.0035 | 0.177 ± 0.015 | 0.814 ± 0.010 | 0.395 ± 0.024 | 0.0097 | 0.99 ± 0.04 | 0.98 |
| MLP-B | 0.2492 ± 0.0112 | 0.0707 ± 0.0035 | 0.177 ± 0.016 | 0.814 ± 0.010 | 0.397 ± 0.023 | 0.0096 | 0.99 ± 0.04 | 0.99 |
| MLP-C | 0.2490 ± 0.0109 | 0.0706 ± 0.0035 | 0.178 ± 0.015 | 0.815 ± 0.009 | 0.395 ± 0.024 | 0.0093 | 1.00 ± 0.02 | 0.98 |
| *StatsBomb xG (reference)* | 0.2469 ± 0.0122 | 0.0697 ± 0.0038 | 0.189 ± 0.012 | 0.818 ± 0.009 | 0.415 ± 0.017 | 0.0116 | 1.05 ± 0.04 | 0.97 |

- Every learned model clearly beats the constant baseline, with a Brier skill score of about 0.18.
- The four learned models differ by less than 0.0005 in log loss. That is about 20 times smaller than the variation between splits (std ≈ 0.011).
- Calibration is good for all of them: calibration slope ≈ 1, ECE ≈ 0.01, and total predicted xG within 2.5% of the actual goals.
- ECE is not meaningful for the constant baseline, because equal-mass bins do not apply to constant predictions.

### 3.2 Does depth help? (paired match-level bootstrap, 95% CI, per split)

| Comparison (A − B) | Mean Δ log loss | Splits where A is significantly better | Splits where B is significantly better | Splits with no significant difference |
|---|---|---|---|---|
| MLP-B − MLP-A | +0.00001 | 0 | 0 | 5 |
| MLP-B − LogReg | −0.00030 | 1 | 0 | 4 |
| MLP-A − LogReg | −0.00031 | 1 | 0 | 4 |
| MLP-C − MLP-B | −0.00021 | 0 | 0 | 5 |

For the Brier score, no comparison is significant in any split.

**Conclusion:** the deeper MLP-B gives no meaningful improvement over MLP-A or Logistic Regression. Logistic Regression on these features is about as good as any of the neural networks. This matches the expectation in the proposal that greater complexity does not automatically lead to better probability estimates.

### 3.3 Calibration by distance and angle (predicted − observed goal rate, mean over splits)

| Distance | LogReg | MLP-A | MLP-B | MLP-C |
|---|---|---|---|---|
| 0–6 m | **+0.018** | −0.003 | −0.000 | −0.006 |
| 6–12 m | −0.002 | −0.007 | −0.003 | −0.004 |
| 12–18 m | −0.005 | −0.005 | −0.002 | −0.005 |
| 18–25 m | +0.002 | +0.000 | +0.000 | −0.001 |
| >25 m | +0.003 | +0.001 | +0.001 | +0.000 |

| Angle | LogReg | MLP-A | MLP-B | MLP-C |
|---|---|---|---|---|
| 45–60° | −0.012 | −0.016 | −0.012 | −0.012 |
| >60° | **+0.023** | +0.003 | +0.006 | +0.000 |

This is where the neural networks have a small, consistent advantage. Logistic Regression overestimates the chance of very close shots by about 2 percentage points: by 1.8 points at 0–6 m and by 2.3 points at angles above 60°. The MLPs stay within about 0.6 points in the same ranges. These extreme shots are rare, so the advantage does not show in the overall scores.

All models slightly underestimate shots taken at 45–60° (by 1–2 points).

Figures: `outputs/eval/reliability_diagram.png` and `outputs/eval/calibration_by_distance.png`.

### 3.4 Freeze-frame features (sensitivity analysis)

| Model | Log loss: base features only | Log loss: with freeze-frame | ROC-AUC: base features only | ROC-AUC: with freeze-frame |
|---|---|---|---|---|
| LogReg | 0.2583 | 0.2495 | 0.796 | 0.814 |
| MLP-A | 0.2571 | 0.2492 | 0.798 | 0.814 |
| MLP-B | 0.2570 | 0.2492 | 0.797 | 0.814 |

Adding the goalkeeper and defender positions improves every model by about 0.008–0.009 in log loss. That is 20–30 times larger than the difference between architectures. The **information in the inputs matters much more than network depth**.

Without the freeze-frame features, the MLPs are slightly ahead of Logistic Regression (Δ log loss ≈ −0.001 to −0.0013). This is still significant in at most one split.

### 3.5 External test (6 tournaments, 7,508 shots, one evaluation)

The final models are trained on all league data. For each model, the hyper-parameters are the configuration selected most often across the 5 splits. Early stopping uses a grouped 15% validation set taken from the league matches.

| Model | Log loss | Brier | ROC-AUC | Calib. slope | Σ xG / goals |
|---|---|---|---|---|---|
| Constant | 0.3003 | 0.0811 | 0.500 | – | 1.06 |
| LogReg | 0.2471 | 0.0692 | 0.796 | 0.91 | 1.03 |
| MLP-A | 0.2478 | 0.0695 | 0.794 | 0.94 | 1.06 |
| MLP-B | 0.2482 | 0.0695 | 0.794 | 0.88 | 1.09 |
| MLP-C | 0.2477 | 0.0693 | 0.795 | 0.91 | 1.03 |
| *StatsBomb xG* | 0.2442 | 0.0677 | 0.796 | 1.00 | 1.03 |

- The models transfer well to international tournaments: ROC-AUC is about 0.79 and the Brier skill score about 0.14–0.15.
- The calibration slopes are below 1 (0.88–0.94) and total xG exceeds the goals by 3–9%. So the models are slightly overconfident, which suggests a mild distribution shift.
- MLP-B is the most overconfident. It overestimates the goal rate at 0–6 m by 4.7 points (41.1% predicted vs 36.4% observed).
- None of the pairwise differences is significant (bootstrap 95% CIs include 0).

### 3.6 Training behaviour and error analysis

- **Training:** validation loss reaches its minimum after about 20–150 epochs, and there is no sign of overfitting (`outputs/eval/learning_curves.png`). For MLP-C the training loss lies above the validation loss. This is because dropout is active during training and switched off during validation.
- **Prediction bands:** MLP-B is well calibrated within each band of predictions:

  | Predicted xG band | Mean prediction | Observed goal rate |
  |---|---|---|
  | 0–0.05 | 0.025 | 0.024 |
  | 0.4–1.0 | 0.548 | 0.559 |

- **Largest errors:** the biggest misses (xG ≈ 0.8, no goal) are shots from 2–7 m at wide angles. StatsBomb's xG for them is similarly high (0.56–0.88), so these are genuine misses rather than model failures. The least likely goals (xG < 0.01) are long-range shots from 25–37 m.

  Lists: `outputs/eval/errors_high_xg_misses.csv` and `outputs/eval/errors_low_xg_goals.csv`.

### 3.7 Data size: would more shots help?

In every split the models were retrained on 25%, 50% and 75% of the training matches. The subsets are nested and sampled by match, the validation and test sets do not change, and every run is tuned on the same grids as the main experiment. The 100% row is the main experiment itself.

| Training matches | Training shots | LogReg | MLP-A | MLP-B |
|---|---|---|---|---|
| 25% | 6,520 | 0.2512 | 0.2508 | 0.2509 |
| 50% | 13,069 | 0.2503 | 0.2495 | 0.2495 |
| 75% | 19,718 | 0.2500 | 0.2494 | 0.2492 |
| 100% | 26,292 | 0.2495 | 0.2492 | 0.2492 |

(Test log loss, mean over 5 splits.)

- **Below 50% the amount of data matters.** Going from 25% to 50% improves log loss by 0.0009–0.0014, significantly in 2 of 5 splits for every model.
- **Above 75% the curve is flat for the MLPs.** The last quarter of the data changes the log loss by −0.0002 (MLP-A) and 0.0000 (MLP-B), and in no split is the change significant. Logistic Regression still gains 0.0005 on average, also without significance in any split.
- **Conclusion:** with these features the MLPs are practically saturated at about 20,000 shots. Even the whole step from 6,500 to 26,300 shots (0.0017) is about 5 times smaller than the gain from the freeze-frame features (0.008–0.009). So collecting more shots of the same kind is not a promising direction, and single-team seasons, which would add selection bias, were not added.

Figure: `outputs/eval/learning_curve_data_size.png`. Tables: `outputs/eval/data_size_*.csv`.

### 3.8 Additional experiment: CNN on raw freeze-frames

The main comparison gives the networks hand-made numbers. This experiment asks two questions. Can a network learn the positional information by itself from the raw player positions? And does the raw picture contain anything that the hand-made features miss?

- **Input image:** 40 × 40 cells of 1 yard, turned so that the ball is always in the same cell and the goal is straight ahead. The four channels are the goalkeeper, the opponents, the teammates and the shooting cone. Each player is a small Gaussian blob. The ball needs no channel, because its cell never changes. 1,123 of the 44,995 shots are taken from more than 36 yards, so the goal lies outside their image; their distance is still in the tabular input.
- **Network:** three convolution layers with batch normalization (16, 32 and 32 filters, with two constant coordinate channels), global average and max pooling, then the tabular features are added and the dense part of MLP-B follows (64 and 32 neurons).
- **Two variants:** *CNN-base* gets the image and the base features only. *CNN-full* gets the image and all features.
- **Protocol:** same splits, preprocessing, early stopping, metrics and bootstrap as the main experiment. The grid is smaller (4 configurations: dropout ∈ {0, 0.3} × weight decay ∈ {0, 1e-3}, with learning rate 0.001 and batch size 256), because one run takes several minutes on a CPU. The network and this grid were fixed after looking at validation losses of a few first runs. Test results were not looked at before that.

| Model | Positional input | Log loss | Brier | ROC-AUC | ECE | Calib. slope |
|---|---|---|---|---|---|---|
| LogReg | none | 0.2583 ± 0.0119 | 0.0730 | 0.796 | 0.0101 | 1.02 |
| MLP-B | none | 0.2570 ± 0.0113 | 0.0728 | 0.797 | 0.0087 | 0.98 |
| **CNN-base** | image | 0.2525 ± 0.0142 | 0.0718 | 0.811 | 0.0126 | 0.94 |
| MLP-B | hand-made features | 0.2492 ± 0.0112 | 0.0707 | 0.814 | 0.0096 | 0.99 |
| **CNN-full** | image + hand-made features | 0.2496 ± 0.0111 | 0.0709 | 0.814 | 0.0117 | 0.99 |

| Comparison (A − B) | Mean Δ log loss | Range over splits | A significantly better | B significantly better |
|---|---|---|---|---|
| CNN-base − MLP-B without freeze-frame | −0.0045 | −0.0110 to +0.0021 | 3 of 5 | 0 of 5 |
| CNN-base − MLP-B with all features | +0.0033 | −0.0009 to +0.0094 | 0 of 5 | 2 of 5 |
| CNN-full − MLP-B with all features | +0.0004 | −0.0018 to +0.0015 | 0 of 5 | 0 of 5 |
| CNN-full − LogReg with all features | +0.0001 | −0.0044 to +0.0024 | 1 of 5 | 0 of 5 |

- **The CNN learns positional information by itself.** Without any hand-made player features it closes on average about 58% of the gap between MLP-B without and with these features (0.0045 of 0.0078).
- **It does not learn it as well or as reliably.** The result changes a lot between splits: in one split the CNN matches the hand-made features, in another it is no better than having no positional information.
- **The image adds nothing on top of the hand-made features.** CNN-full is not significantly different from MLP-B in any split.
- **The CNN overfits quickly.** The best validation loss comes after 6–16 epochs, while the training loss keeps falling. Dropout did not solve this: it was selected in only 1 of 10 cases.

**External test (6 tournaments, one evaluation, same protocol as section 3.5):**

| Model | Log loss | Brier | ROC-AUC | Calib. slope | Σ xG / goals |
|---|---|---|---|---|---|
| LogReg | 0.2471 | 0.0692 | 0.796 | 0.91 | 1.03 |
| MLP-B | 0.2482 | 0.0695 | 0.794 | 0.88 | 1.09 |
| CNN-base | 0.2496 | 0.0698 | 0.790 | 0.88 | 1.15 |
| CNN-full | 0.2466 | 0.0688 | 0.796 | 1.02 | 1.17 |

- CNN-full has the lowest log loss and Brier score of our models here. Its Brier score is significantly better than that of MLP-B (difference −0.0007, 95% CI −0.0013 to −0.00004), but neither its log loss nor any comparison with Logistic Regression is significant.
- At the same time it overestimates the total number of goals by 17%, more than any other model.
- This is a single training run on one test set, and the league splits show no such advantage. We read it as a hint that the image might help under a distribution shift, not as evidence that the CNN is better.

Figures: `outputs/eval/cnn_comparison.png` (all models, split by split) and `outputs/eval/cnn_input_examples.png` (what the network sees). Tables: `outputs/eval/cnn_*.csv` and `outputs/eval/external_cnn_*.csv`.

### 3.9 Interactive GUI

`gui/index.html` opens in any browser, without Python or an internet connection. The user drags the ball, goalkeeper, opponents and teammates on a pitch, sets the body part, technique, shot type and situation, and sees the xG of all six models side by side, together with the image that the CNN receives. It can start from nine real tournament shots, which were not used for training, and shows what happened and StatsBomb's xG for them.

The final models of sections 3.5 and 3.8 are exported to JavaScript. `gui/test.html` checks this version against the Python predictions on 300 tournament shots. The largest difference is below 0.0001.

## 4. Discussion

1. **Depth:** across five repeated match-grouped splits, MLP-B (two hidden layers) does not improve on MLP-A (one hidden layer) or on Logistic Regression in log loss or Brier score. With 37k shots and well-designed geometric features (distance, angle, shooting cone), the relationship is close to linear on the logit scale.
2. **Where the ANNs help:** the MLPs model the non-linear rise in scoring probability for very close, wide-angle shots better than Logistic Regression. They are better calibrated in the 0–6 m and >60° ranges.
3. **Features beat architecture:** adding the freeze-frame features improves every model about 20–30 times more than changing the architecture does.
4. **Hand-made features versus learned features:** a CNN can extract much of the positional information from raw player positions, but with about 26,000 training shots it stays behind a few well-chosen numbers, and on the league data it adds nothing to them. For this problem and data size, domain knowledge in the inputs is worth more than a more powerful network.
5. **Data size:** the MLPs are saturated at about 20,000 shots, so more data of the same kind would hardly help. The remaining gap to StatsBomb's model is more likely to come from information that our inputs do not contain.
6. **Comparison with a professional model:** StatsBomb's xG is still slightly better (0.2469 vs 0.2490 log loss). It is trained on much more data and on features that we do not have (for example, shot height and the full positional context). Our models reach about 94% of its Brier skill.

## 5. Limitations

- Only one club season (2015/16) of men's football. The tournament results show a mild calibration shift.
- Freeze-frames are manually annotated snapshots and do not always include all 22 players.
- Some shot context is not observed: ball height, shooter skill and goalkeeper movement.
- The hyper-parameter grids are small (20 configurations per MLP), so other optimizers or learning-rate schedules were not explored. A wider weight-decay grid (up to 1e-2) did not change any selection, so the regularization range is adequately covered.
- The CNN had a smaller tuning budget than the MLPs (4 instead of 20 configurations) and only one basic design was studied in full. A larger budget, data augmentation or a network made for sets of players (such as DeepSets) could do better, so the result does not show that raw positions are useless in general.
- The repeated splits share matches, so the 5 test sets are not independent. Their standard deviation shows stability, but it is not an independent-sample confidence interval.

## 6. Future work

The learning curve, the CNN and the GUI that were planned in the progress report are done (sections 3.7–3.9). None of the ideas below has been carried out.

1. **New information instead of bigger models:** type of assist (through ball, cross, cut-back), speed of the attack, and the goalkeeper's position relative to the shooting line. Sections 3.4, 3.7 and 3.8 all suggest that this is where improvement can come from.
2. **Networks for sets of players:** a DeepSets model takes the players as an unordered set of coordinates, so it needs no image and fewer design choices than the CNN.
3. **Another classical baseline:** gradient boosting on the same features.

## 7. Reproduction

```powershell
.\.venv\Scripts\python.exe src\extract_shots.py data\statsbomb data\shots.csv
.\.venv\Scripts\python.exe src\eda.py
.\.venv\Scripts\python.exe src\make_splits.py
.\.venv\Scripts\python.exe src\train.py full
.\.venv\Scripts\python.exe src\train.py noff
.\.venv\Scripts\python.exe src\evaluate.py
.\.venv\Scripts\python.exe src\external_test.py
.\.venv\Scripts\python.exe src\learning_curve.py                 # section 3.7
.\.venv\Scripts\python.exe src\extract_freeze_frames.py          # needs the raw data; its output is in the repository
.\.venv\Scripts\python.exe src\train_cnn.py                      # section 3.8, about 80 minutes on a 6-core laptop CPU
.\.venv\Scripts\python.exe src\evaluate_cnn.py
.\.venv\Scripts\python.exe src\external_cnn.py
.\.venv\Scripts\python.exe src\export_gui.py                     # section 3.9
```

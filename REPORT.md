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

## 4. Discussion

1. **Depth:** across five repeated match-grouped splits, MLP-B (two hidden layers) does not improve on MLP-A (one hidden layer) or on Logistic Regression in log loss or Brier score. With 37k shots and well-designed geometric features (distance, angle, shooting cone), the relationship is close to linear on the logit scale.
2. **Where the ANNs help:** the MLPs model the non-linear rise in scoring probability for very close, wide-angle shots better than Logistic Regression. They are better calibrated in the 0–6 m and >60° ranges.
3. **Features beat architecture:** adding the freeze-frame features improves every model about 20–30 times more than changing the architecture does.
4. **Comparison with a professional model:** StatsBomb's xG is still slightly better (0.2469 vs 0.2490 log loss). It is trained on much more data and on features that we do not have (for example, shot height and the full positional context). Our models reach about 94% of its Brier skill.

## 5. Limitations

- Only one club season (2015/16) of men's football. The tournament results show a mild calibration shift.
- Freeze-frames are manually annotated snapshots and do not always include all 22 players.
- Some shot context is not observed: ball height, shooter skill and goalkeeper movement.
- The hyper-parameter grids are small (20 configurations per MLP), so other optimizers or learning-rate schedules were not explored. A wider weight-decay grid (up to 1e-2) did not change any selection, so the regularization range is adequately covered.
- The repeated splits share matches, so the 5 test sets are not independent. Their standard deviation shows stability, but it is not an independent-sample confidence interval.

## 6. Future work

The work below is planned. None of it has been carried out yet, so there are no results for it in this report.

1. **Data size (learning curve):** train on 25%, 50%, 75% and 100% of the training matches in each split and track test log loss. If the curve is still falling at 100%, more unbiased data would help. If it is flat, the models are saturated and new features matter more than new data.
2. **Distillation analysis (supplementary):** train a student model on the StatsBomb xG of the training shots only, and evaluate it on the real outcomes. This shows whether the gap to StatsBomb comes from our features or from label noise and limited data. It is reported separately and is not part of the main model comparison.
3. **CNN on raw freeze-frames:** turn each freeze-frame into a small image of the area around the goal, with separate channels for opponents, teammates, the goalkeeper and the shooting cone, and combine a CNN with the tabular features. This tests whether a neural network can learn positional information from raw data instead of hand-crafted features. It uses the same splits, metrics and bootstrap as the main comparison.
4. **Interactive GUI:** a simple application where the user places a shot on a pitch, sets the shot type, body part and the positions of the goalkeeper and defenders, and sees the predicted xG of each model side by side. It will use the final trained models and make the results easier to explore and present.
5. **Final report and poster** with the main figures and conclusions.

## 7. Reproduction

```powershell
.\.venv\Scripts\python.exe src\extract_shots.py data\statsbomb data\shots.csv
.\.venv\Scripts\python.exe src\eda.py
.\.venv\Scripts\python.exe src\make_splits.py
.\.venv\Scripts\python.exe src\train.py full
.\.venv\Scripts\python.exe src\train.py noff
.\.venv\Scripts\python.exe src\evaluate.py
.\.venv\Scripts\python.exe src\external_test.py
```

# Expected Goals (xG) Prediction: Shallow vs Deeper MLPs vs Logistic Regression

COM4573 Artificial Neural Networks semester project (Ankara University, Fall 2026–2027).

The project predicts the probability that a non-penalty football shot ends in a goal (expected goals, xG). It compares two neural networks with Logistic Regression:

- **MLP-A:** one hidden layer (32 neurons)
- **MLP-B:** two hidden layers (64 and 32 neurons)
- **MLP-C (optional):** MLP-B with Dropout(0.3)
- **Logistic Regression:** conventional baseline

The models learn only from real goal / no-goal outcomes. StatsBomb's own xG is used only as a reference on the test sets.

The full method and results are in [REPORT.md](REPORT.md).

## Data

[StatsBomb Open Data](https://github.com/statsbomb/open-data):

- **Main set:** 2015/16 Premier League, La Liga, Serie A and Ligue 1 (1,517 matches, 37,487 non-penalty shots).
- **External test:** World Cup 2018 and 2022, Euro 2020 and 2024, AFCON 2023 and Copa América 2024 (314 matches, 7,508 shots).

The extracted shot table (`data/shots.csv`) and the split indices (`data/splits/`) are in this repository. The raw JSON files (over 5 GB) are not. You only need them to run `extract_shots.py` again:

```powershell
git clone --depth 1 https://github.com/statsbomb/open-data.git statsbomb-open-data
Move-Item statsbomb-open-data\data data\statsbomb
```

## Setup

Python 3.14 was used.

```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
```

## Reproduction

```powershell
.\.venv\Scripts\python.exe src\extract_shots.py data\statsbomb data\shots.csv   # needs the raw data
.\.venv\Scripts\python.exe src\eda.py
.\.venv\Scripts\python.exe src\make_splits.py
.\.venv\Scripts\python.exe src\train.py full
.\.venv\Scripts\python.exe src\train.py noff
.\.venv\Scripts\python.exe src\evaluate.py
.\.venv\Scripts\python.exe src\external_test.py
```

## Structure

| Path | Contents |
|---|---|
| `src/extract_shots.py` | Builds the shot table and features from StatsBomb events and freeze-frames |
| `src/eda.py` | Exploratory tables and figures |
| `src/make_splits.py` | Five repeated 70/15/15 splits grouped by match |
| `src/models.py`, `src/train.py` | Models, hyper-parameter grids, training with early stopping |
| `src/metrics.py`, `src/evaluate.py` | Metrics, calibration, match-level bootstrap |
| `src/external_test.py` | Final models evaluated on the tournament data |
| `outputs/` | EDA, predictions, metric tables and figures |

## Data licence

StatsBomb Open Data is used under the [StatsBomb public data user agreement](https://github.com/statsbomb/open-data/blob/master/LICENSE.pdf). Data provided by StatsBomb.

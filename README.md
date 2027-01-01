# ⚡ VoltAhead

**EV Charging Station Availability Prediction and Recommendation System**  
**Course:** ISE308 — Artificial Intelligence and Expert Systems  
**Repository:** https://github.com/sametsav/VoltAhead

## Overview

VoltAhead is an offline machine-learning prototype that predicts whether an EV charging station will have at least one available charger **30, 40, or 60 minutes** after a selected historical time. It ranks nearby stations using predicted availability and distance and displays recommendations in an interactive Streamlit interface.

The current application uses **historical UrbanEV data from Shenzhen**. It does **not** show real-time station availability, connect to live chargers, or make real-world reservations.

### Main Features

- **Historical Replay:** Reconstructs station conditions from a recorded timestamp without using future occupancy as model input.
- **Random Forest Prediction:** Uses a trained Random Forest model to estimate the probability of charger availability.
- **Station Recommendations:** Filters nearby charging stations and ranks them based on predicted availability and distance.
- **Interactive Map:** Displays the top three recommended stations with clickable markers.
- **Interactive Recommendation Cards:** Selecting a station on the map highlights its corresponding recommendation card.
- **Model Evaluation:** Includes evaluation scripts, model comparison notebooks, figures, and tables.

## System Architecture

```text
Historical UrbanEV Dataset
          |
          v
src/historical_replay.py
          |
          | Historical snapshot and temporal features
          v
src/prediction_integration.py
          |
          | Random Forest availability probabilities
          v
src/recommendation.py
          |
          | Distance filtering and station ranking
          v
app/backend_adapter.py
          |
          | Backend integration and validation
          v
app/streamlit_app.py
          |
          v
Interactive VoltAhead Dashboard
```

The application uses the **real backend by default**.

An optional mock mode is available for interface testing. Mock predictions are explicitly labeled and are not presented as real model results.

## Project Structure

```text
VoltAhead/
├── app/
│   ├── streamlit_app.py
│   ├── backend_adapter.py
│   ├── contract.py
│   └── stations.py
│
├── data/
│   └── VoltAhead_Dataset.zip
│
├── docs/
│   ├── historical_replay.md
│   ├── recommendation.md
│   ├── evaluation.md
│   └── ui_backend_contract.md
│
├── notebooks/
│   └── EDA, preprocessing, and modeling notebooks
│
├── outputs/
│   ├── figures/
│   ├── tables/
│   └── models/
│
├── scripts/
│   └── replay_demo.py
│
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── historical_replay.py
│   ├── prediction_integration.py
│   ├── recommendation.py
│   └── models/
│
├── tests/
├── requirements.txt
├── requirements-dev.txt
└── README.md
```

## Installation

All commands should be executed from the root directory of the repository.

### 1. Clone the Repository

```bash
git clone https://github.com/sametsav/VoltAhead.git
cd VoltAhead
```

To access the redesigned interface before it is merged into `main`:

```bash
git switch feature/ui-redesign
```

### 2. Create a Virtual Environment

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

The verified development environment uses Python 3.14.6.

Saved machine-learning pipelines may depend on the versions of the libraries used during training. Model environment details are available in `outputs/tables/random_forest_initial_metadata.json`.

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

For development and testing:

```bash
python -m pip install -r requirements-dev.txt
```

The development dependencies include `pytest`, which is required by some tests even when the test suite is executed using `unittest`.

Additional libraries such as XGBoost and LightGBM may be required to reproduce their respective modeling notebooks.

## Dataset Setup

The project uses the **UrbanEV dataset**, containing historical charging station observations from Shenzhen, China.

Dataset source: https://doi.org/10.5061/dryad.np5hqc04z

The selected dataset contains:

- 100 charging stations
- Five-minute observation intervals
- Historical observations from December 1, 2022, to February 28, 2023
- Charger availability and occupancy information

### Extract the Dataset

The repository contains:

```text
data/VoltAhead_Dataset.zip
```

Extract the archive into the `data/` directory:

```bash
unzip -n data/VoltAhead_Dataset.zip -d data/
```

After extraction, the following files should be available:

```text
data/selected_stations.csv
data/selected_stations_data.csv
```

The application loads these files through the shared data-loading implementation.

Missing observations are not interpreted as zero available chargers.

The dataset archive is currently included in the repository, while extracted CSV files and generated caches should remain local.

## Random Forest Model Setup

The application uses a previously trained **initial Random Forest model**.

The model artifact must be located at:

```text
outputs/models/random_forest/initial_model.joblib
```

**Important:** The trained model file is not included in the GitHub repository ZIP.

To run the application with the real backend, obtain the original model artifact from the project team and place it at the path above.

The application does not automatically retrain the model.

### Model Verification

The expected SHA-256 checksum is:

```text
59971b14c5354140658be2fff4f87f749283b831695e086a88aadd841fddb2b1
```

On macOS, verify the model with:

```bash
shasum -a 256 outputs/models/random_forest/initial_model.joblib
```

Additional model information is stored in:

```text
outputs/tables/final_model_config.json
outputs/tables/random_forest_initial_metadata.json
```

Only load model files obtained from trusted sources, since Joblib deserialization can execute code.

## Running the Application

Start the Streamlit application:

```bash
python -m streamlit run app/streamlit_app.py
```

The application will open in your browser.

### Search Settings

Users can configure:

1. **Location:** Select Station Area Center or Enter Coordinates.
2. **Search Radius:** Choose a radius between 0.2 and 10 km.
3. **Arrival Time:** Select a prediction horizon of 30, 40, or 60 minutes.
4. **Demo Settings:** Optionally select a historical date and time.
5. **Find Stations:** Generate station availability predictions and recommendations.

### Interactive Dashboard

The interface contains three main sections.

**Search Settings**

Allows users to configure their location, radius, prediction horizon, and historical replay settings.

**Interactive Map**

Displays the top three recommended charging stations.

Each numbered station marker can be selected to highlight the matching recommendation card.

**Recommended Stations**

Displays the highest-ranked stations with:

- Station ID
- Distance from the selected location
- Predicted availability probability
- Prediction horizon
- Interactive station selection

Users can also expand the complete recommendation list.

**Note:** The application uses historical simulation data. It does not retrieve live charger availability or guarantee that a charger is currently available.

### Optional Mock Mode

Mock mode is available for interface development without real model inference.

macOS / Linux:

```bash
VOLTAHEAD_BACKEND=mock python -m streamlit run app/streamlit_app.py
```

Windows PowerShell:

```powershell
$env:VOLTAHEAD_BACKEND = "mock"
python -m streamlit run app/streamlit_app.py
```

Mock predictions are clearly labeled.

The real backend does not silently fall back to mock mode when required files are missing.

## Data Preprocessing

The shared preprocessing implementation is located in:

```text
src/preprocessing.py
```

The corresponding notebook is:

```text
notebooks/05_preprocessing.ipynb
```

### Preprocessing Workflow

The preprocessing pipeline:

1. Loads historical charging station observations.
2. Constructs temporal features.
3. Generates historical lag features.
4. Creates horizon-specific binary prediction targets.
5. Removes observations with missing required values.
6. Splits the dataset chronologically.
7. Produces model-ready training, validation, and test datasets.

### Prediction Target

The prediction target is defined as:

```text
Y(t+h) = 1 if at least one charger is available at time t+h
Y(t+h) = 0 otherwise
```

Supported horizons:

```text
h = 30, 40, 60 minutes
```

### Input Features

The preprocessing pipeline prepares 16 candidate input features, including:

- Station identity
- Hour of day
- Day of week
- Current idle chargers
- Current busy chargers
- Station capacity
- Occupancy information
- Historical lag values
- Prediction horizon

The authoritative feature list is stored in `FEATURE_COLUMNS` in `src/preprocessing.py`.

### Chronological Data Split

The modeling configuration uses a 52-day subset of the historical dataset.

| Dataset | Period | Prediction Examples | Stations |
|---|---|---:|---:|
| Training | Dec 1, 2022 – Jan 5, 2023 | 2,798,569 | 91 |
| Validation | Jan 6 – Jan 13, 2023 | 618,726 | 90 |
| Test | Jan 14 – Jan 21, 2023 | 620,433 | 93 |

Chronological splitting prevents future observations from being included in earlier training periods.

### Running Preprocessing

```python
from src.preprocessing import run_preprocessing, FEATURE_COLUMNS

train, validation, test = run_preprocessing()

X_train = train[FEATURE_COLUMNS]
y_train = train["target"]

X_val = validation[FEATURE_COLUMNS]
y_val = validation["target"]

X_test = test[FEATURE_COLUMNS]
y_test = test["target"]
```

The function returns model-ready DataFrames. It does not automatically export Parquet files.

## Machine Learning Models

The project includes experimentation with several machine-learning approaches:

- Logistic Regression
- Random Forest
- XGBoost
- LightGBM
- Baseline methods

Model training implementations and experiments are available under:

```text
src/models/
notebooks/
outputs/
```

### Application Model

The current Streamlit application uses the saved **initial Random Forest model** for inference.

The classification threshold is:

```text
0.50
```

The model estimates the probability that a charging station will have at least one available charger at the requested future timestamp.

The recommendation system then combines these predictions with geographic distance filtering and ranking.

## Historical Replay

The historical replay module is implemented in:

```text
src/historical_replay.py
```

It reconstructs the conditions of charging stations at a selected historical timestamp.

The replay process uses:

- Historical charger availability
- Station metadata
- Temporal information
- Past observations and lag features

Future charger occupancy is not used as an input when constructing predictions.

More information:

[Historical Replay Documentation](docs/historical_replay.md)

## Recommendation System

The recommendation system is implemented in:

```text
src/recommendation.py
```

It performs:

1. Geographic distance calculation.
2. Search-radius filtering.
3. Validation of station predictions.
4. Ranking of eligible stations.
5. Returning station recommendations to the application.

Additional details:

[Recommendation Documentation](docs/recommendation.md)

## Model Evaluation

The project includes reusable model evaluation functionality and model comparison experiments.

Evaluation covers metrics such as:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC, where applicable
- Performance across prediction horizons
- Station-level evaluation

Additional information:

[Evaluation Documentation](docs/evaluation.md)

## Testing

The repository includes unit and integration tests covering the backend, prediction, recommendation, historical replay, evaluation, and Streamlit interface.

Run the complete test suite:

```bash
python -m unittest discover -s tests -v
```

### Latest Verified Test Results

```text
Ran 75 tests in 1.961s

OK (skipped=1)
```

Summary:

| Result | Count |
|---|---:|
| Total tests | 75 |
| Passed | 74 |
| Failed | 0 |
| Errors | 0 |
| Skipped | 1 |

The skipped test requires the optional `initial_validation.parquet` artifact.

The following warnings may appear:

- Pandas `Timestamp.dayofweek` deprecation warnings
- Streamlit `ScriptRunContext` warnings when testing outside the normal Streamlit runtime

These warnings do not indicate a failed test run.

## Collaboration and Version Control

VoltAhead is developed collaboratively using Git and GitHub.

The workflow uses:

- Feature branches for individual development tasks
- Pull requests for code review
- A shared `main` branch
- Automated tests before merging

Only source code, documentation, tests, and approved project outputs should be committed.

Do not commit virtual environments, extracted dataset CSV files, temporary caches, or serialized model artifacts.

## Limitations

The current implementation has several limitations:

- The application is an offline historical replay prototype.
- It does not provide live charging station availability.
- Predictions are based on the selected Shenzhen UrbanEV dataset.
- The model artifact must be provided separately.
- Missing station observations may reduce prediction coverage.
- Predicted probabilities are estimates, not guarantees.
- The application does not support real charging reservations.

## Additional Documentation

- [Historical Replay](docs/historical_replay.md)
- [Recommendation System](docs/recommendation.md)
- [Evaluation](docs/evaluation.md)
- [UI and Backend Contract](docs/ui_backend_contract.md)

---

**VoltAhead — Predicting EV Charging Availability with Machine Learning**
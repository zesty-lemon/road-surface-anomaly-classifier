# Road Surface Classification from Accelerometer Data

Classifies road surface anomalies from vertical-acceleration time series recorded in a moving vehicle. The project compares **logistic regression**, **random forests** and a **1D convolutional neural network** on five classes: *worn-out road, regular road, potholes, asphalt bumps* and *metal bumps*.

## Data

The data is the González et al. (2017) dataset, included in [`data/gonzalez_2017/`](data/gonzalez_2017/). It holds 500 vertical-acceleration series sampled at 50 Hz, 100 per class.

> L. C. González et al., "Learning Roadway Surface Disruption Patterns Using the Bag of Words Representation," *IEEE T-ITS*, vol. 18, no. 11, 2017. Source: [accelerometer.xyz/datasets](https://www.accelerometer.xyz/datasets/)

## Approach

1. **Preprocessing:** optional Savitzky–Golay smoothing (window 9, order 3), then linear interpolation of every series to a fixed length of 50 samples.
2. **Feature engineering:** 14 summary statistics per series (mean, std, RMS, peak-to-peak, skew, kurtosis, zero crossings, entropy, peak count and prominence, and others), appended to the resampled signal.
3. **Models**, trained on a 70/30 stratified split:
   - Logistic regression (standardised features)
   - Random forest, including 5-fold cross-validation and a randomized hyperparameter search
   - 1D CNN: four Conv1D layers (64→128 filters), global average pooling, dense + dropout, Adam and early stopping

## Results

All scores are on the held-out test set of 150 series (30 per class).

| Model | Test accuracy | Macro F1 |
|---|---|---|
| Logistic regression | 38.7% | 0.39 |
| Random forest (200 trees) | 70.7% | 0.71 |
| Random forest (random search tuned) | 72.0% | 0.72 |
| **1D CNN** | **92.0%** | **0.92** |

The random forest scored 73.8% ± 4.2% under 5-fold cross-validation. The CNN classifies potholes, asphalt bumps and metal bumps almost perfectly (F1 ≥ 0.98, AUC = 1.0). The hardest distinction is *worn-out* versus *regular* road, the two classes with no distinct impact event.

<img src="plots/roc_curve_cnn_model_2.png" width="500">

The full reports, with per-class precision and recall, AUCs and search results, are in [`trained_models/`](trained_models/).

## Running it

```bash
pip install -r requirements.txt

# Train and evaluate every model (logistic regression, random forest + search, 1D CNN).
# Outputs go to trained_models/<model>/sandbox/Training_<timestamp>/
python main.py

# Classify example recordings with the saved, tuned random forest
python use_trained_random_forest_model.py
```

Run the scripts from the repository root: the data paths in `constants.py` are relative.

## Layout

```
main.py                              train + evaluate all models
create_train_random_forest_logreg.py preprocessing, features, LR / RF training + reports
create_train_cnn.py                  1D CNN training + reports
use_trained_random_forest_model.py   inference with a saved model
constants.py                         class labels and paths
data/                                González 2017 dataset
trained_models/                      saved models and evaluation reports
plots/                               example signals (raw vs. smoothed), ROC curve
```

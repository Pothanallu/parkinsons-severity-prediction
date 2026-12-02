# Parkinson's Disease Severity Prediction using Hybrid Deep Learning Models

Deep learning project that predicts Parkinson's disease severity (UPDRS score) from voice measurements. It compares a basic ANN, a modified ANN, an attention-based model, an ensemble, and a hybrid model.

## Dataset
[Parkinson's Disease Data Set (Kaggle)](https://www.kaggle.com/datasets/vikasukani/parkinsons-disease-data-set)
- 5,875 voice recordings × 22 columns
- Features: patient age, sex, test time, and 16 biomedical voice measurements
- Target: [motor_UPDRS / total_UPDRS, whichever you predicted]

## Approach
1. Data cleaning, scaling, and train/test split
2. Basic ANN (M1) as the baseline
3. Modified ANN (M2) with an improved architecture
4. Attention-based model (M3)
5. Ensemble attention model (M4)
6. Hybrid model (M5)
7. Comparison using MSE, RMSE, MAE, and R²

## Results
| Model | MSE | RMSE | MAE | R² |
|-------|-----|------|-----|-----|
| Basic ANN (M1) | 3.3653 | 1.8345 | 1.1833 | 0.9609 |
| Modified ANN (M2) | 2.3924 | 1.5467 | 1.0214 | 0.9719 |
| **Attention Model (M3)** | **2.3396** | **1.5296** | **0.8012** | **0.9727** |
| Ensemble Attention (M4) | 3.2560 | 1.8044 | 1.1489 | 0.9620 |
| Hybrid (M5) | 4.0886 | 2.0220 | — | 0.9624 |

**Key finding:** The attention-based model (M3) gave the best performance, with the lowest errors and the highest R² of 0.9727.

## Tech Stack
Python, TensorFlow/Keras, Scikit-learn, Pandas, NumPy, Matplotlib, Google Colab

## How to Run
1. Download the dataset from the Kaggle link above
2. Open `notebook.ipynb` in Google Colab
3. Upload the dataset file and run all cells

## Author
Mahesh Pothan Allu

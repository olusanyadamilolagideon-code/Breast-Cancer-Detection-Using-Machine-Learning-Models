# 🩺 Breast Cancer Detection Using Machine Learning Models

A machine learning project that classifies breast tumours as **malignant** (cancer) or **benign** (not cancer) from cell measurements. It compares three models:

1. **Logistic Regression**: a simple linear model and the classic baseline for medical classification
2. **Random Forest**: a group of decision trees that vote on the answer
3. **Support Vector Machine (SVM)**: finds the best boundary between the two classes

> **Disclaimer:** This is an educational project. It is not a diagnostic tool and must not be used for medical decisions.

---

## Goal

The goal is to **detect breast cancer**: for each patient, predict whether a tumour is malignant or benign.

- **1 = Malignant**, meaning cancer positive
- **0 = Benign**, meaning cancer negative (no cancer)

This is a **binary classification** problem.

---

## Dataset

**Breast Cancer Wisconsin (Diagnostic) Dataset**

| | |
|---|---|
| Samples | 569 patients |
| Classes | 212 malignant, 357 benign |
| Features | 30 |
| Missing values | 0 |
| Duplicate rows | 0 |

The data comes from the **Breast Cancer Wisconsin (Diagnostic) dataset** in the UCI Machine Learning Repository.

**Who made it:** Dr. William H. Wolberg (a physician), W. Nick Street and Olvi L. Mangasarian at the University of Wisconsin Hospitals, Madison, USA.

The dataset comes built into scikit-learn (`load_breast_cancer()`), so **you don't need to download anything**.

---

## Tools Used

- **Python**
- **scikit-learn**: loads the dataset, splits the data, scales the features, and builds and evaluates the models
- **pandas**: holds the data as a table
- **matplotlib** and **seaborn**: draw the plots
- **Google Colab**: runs the notebook

---

## Project Structure

```
breast-cancer-detection-ml/
├── README.md
└── Breast_Cancer_Detection.ipynb
```

---

## How to Run

1. Open [Google Colab](https://colab.research.google.com)
2. Click **File → Upload notebook** and select `Breast_Cancer_Detection.ipynb`
3. Click **Runtime → Run all**

Colab already has every library the notebook needs, so there is nothing to install.

---

## Project Steps

1. **Import libraries**: load the tools we need.
2. **Load the data**: load the dataset and split it into features (X) and labels (y). The labels are flipped so that 1 = malignant.
3. **Check the data**: look at its size, class balance, missing values and duplicates. The data is clean, with no missing values and no duplicates.
4. **Explore the data**: plot the number of patients in each class, and draw a correlation heatmap to see how the features relate to each other.
5. **Split the data**: use 80% for training and 20% for testing, keeping the same malignant/benign ratio in both.
6. **Build the models**: each model scales the features first (`StandardScaler`), so that large values such as area don't overpower small ones such as smoothness.
7. **Train and evaluate**: use 5-fold cross-validation on the training set, then test each model on unseen data.
8. **Confusion matrices**: show correct and wrong predictions for each model.
9. **ROC curves**: show how well each model separates cancer from non-cancer cases.
10. **Feature importance**: show which measurements matter most for the predictions.

---

## Evaluation Metrics

- **Accuracy**: the percentage of patients classified correctly
- **Precision**: of the patients the model said had cancer, how many really had it
- **Recall**: of the patients who really had cancer, how many the model caught. **This is the most important metric here**, because missing a cancer is more dangerous than a false alarm.
- **F1 score**: a balance of precision and recall
- **ROC-AUC**: how well the model separates the two classes overall. 1.0 is perfect and 0.5 is random guessing.

---

## Results

All three models were tested on 114 patients they had never seen (72 benign, 42 malignant).

| Model | CV Accuracy | Test Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.974 ± 0.015 | 0.965 | 0.975 | 0.929 | 0.951 | **0.996** |
| Random Forest | 0.960 ± 0.016 | **0.974** | **1.000** | 0.929 | **0.963** | 0.994 |
| SVM (RBF kernel) | 0.971 ± 0.005 | **0.974** | **1.000** | 0.929 | **0.963** | 0.995 |

### Key Findings

1. **All three models performed very well**, with over 96% accuracy and a ROC-AUC above 0.99.
2. **Random Forest and SVM had the highest test accuracy (97.4%)** and perfect precision, so they raised no false alarms.
3. **Logistic Regression had 1 false alarm** but the highest ROC-AUC (0.996).
4. **All three models caught 39 of the 42 cancer cases and missed 3** (recall 0.929).
5. **SVM was the most stable model** across the cross-validation splits (±0.005).
6. The most important features were **size** measurements (worst perimeter, worst area, worst radius) and **shape** measurements (concave points, concavity).

---

## References

- Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1995). *Breast Cancer Wisconsin (Diagnostic)*. UCI Machine Learning Repository. https://doi.org/10.24432/C5DW2B
- Pedregosa et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR* 12, 2825–2830.

# Handwritten Digit Recognition Using Linear and Kernel SVMs

Machine Learning course project (M.Tech AI, College of Engineering Trivandrum), using scikit-learn's `SVC`.

1. **Soft-margin SVM** on two 2-D data sets: decision boundaries, test error and the effect of `C`.
2. **Digit recognition (0 vs 1)**: a hard-margin linear SVM, then a sweep over `C` with 5-fold cross-validation.
3. **Kernel SVM**: an RBF kernel on non-linearly-separable data for `gamma` = 1, 10, 100, 1000.

## Data

| Set | Description | Train / test |
|---|---|---|
| Sets 1, 2 | 2-D points, labels ±1 | 1500 / 500 |
| Digits | 28×28 grayscale images of 0s and 1s (MNIST) | 12,665 / 2,115 |
| Set 3 | 2-D points, not linearly separable | 211 / – |

## Results

| Experiment | Result |
|---|---|
| Part 1 | Test error 0 for `C ≥ 0.01` on both sets |
| Part 2, hard margin | Training error 0, test error 0.00095 (2 / 2,115) |
| Part 2, best `C` by CV | `C = 0.03`, test error 0.00047 (1 / 2,115) |
| Part 3 | Linear SVM error 7.1%; RBF boundary goes from smooth (`gamma = 1`) to over-fitted (`gamma = 1000`) |

## Run

Open `Course_Project_SVM.ipynb` in Google Colab, upload `data5.zip` (course data) when the first cell asks, then **Runtime → Run all**.

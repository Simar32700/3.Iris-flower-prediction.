# Iris Flower Prediction

This beginner machine learning project predicts **setosa**, **versicolor**, or
**virginica** from four flower measurements. It is a classification project:
the answer is a species name rather than a numeric house price.

## 1. Open the project

Open this folder in VS Code, then open Terminal > New Terminal. If your terminal
starts in the parent `mini tops` folder, run:

```powershell
cd "3.Iris flower prediction"
```

## 2. Install the packages

Use Python 3.10 or newer. A virtual environment keeps project packages separate:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Use `.\.venv\Scripts\python.exe` in place of `python` in the commands below
when using that environment. If the packages are already installed in your
current Python environment, you can run the commands directly.

## 3. Prepare the dataset

```powershell
python data_preparation.py
```

This creates `data/iris.csv` using scikit-learn's built-in Iris dataset.
It contains 150 flowers, with 50 examples of each species. No separate CSV
download is needed.

The input columns, all measured in centimetres, are:

| Column | Meaning |
| --- | --- |
| sepal_length | Length of the outer leaf-like flower part |
| sepal_width | Width of the outer leaf-like flower part |
| petal_length | Length of a petal |
| petal_width | Width of a petal |

`species` is the target column that the model learns to predict.

## 4. Train and evaluate

```powershell
python train_model.py
```

Alternatively, run `python main.py`. Both commands also prepare the dataset.
The script splits the data into 120 training flowers and 30 test flowers,
preserving the species balance. It standardizes the inputs using training data
and compares K-Nearest Neighbors (KNN) with k values from 1 to 20 using
five-fold stratified cross-validation on the 120 training flowers. Scaling
is fitted separately inside each fold. The highest mean validation accuracy
selects k; exact ties select the smallest k. The chosen pipeline is refitted
on all 120 training flowers before evaluation on the 30 test flowers.
KNN predicts using the majority species among the k nearest training flowers.
Scaling makes the four measurements comparable when calculating distances.

The terminal prints test accuracy and precision, recall, and F1 scores.
Accuracy is the fraction of test flowers classified correctly. A small test
set gives an approximate performance estimate; perfect predictions on every
future flower are not guaranteed.

Generated files:

- `models/iris_model.joblib`: trained model including the input scaler.
- `results/metrics.json`: accuracy and per-species scores.
- `results/knn_k_comparison.csv`: mean validation accuracy, standard deviation,
  and rank for every k tested. The test set is not used to select k. It has
  already been evaluated in earlier project runs, so its score is not a fresh
  independent confirmation of the entire development process.
- `results/classification_report.txt`: readable evaluation report.
- `results/confusion_matrix.csv`: actual species in rows, predictions in columns.
- `results/test_predictions.csv`: measurements, actual labels, and predictions.

## 5. Predict a new flower

Pass measurements in this exact order: **sepal length, sepal width, petal length,
petal width**.

```powershell
python predict.py 5.1 3.5 1.4 0.2
python predict.py 6.0 2.9 4.5 1.5
python predict.py 6.7 3.0 5.8 2.2
```

The program prints a species and the model's estimated probabilities for all
three classes. These probabilities are model estimates, not guarantees. Enter
positive measurements in centimetres; inputs far outside the training data
may give unreliable predictions.

## How to build the project yourself

1. Create a folder and install pandas, scikit-learn, and joblib.
2. Load Iris with `sklearn.datasets.load_iris(as_frame=True)`.
3. Separate the four input columns (`X`) from the species labels (`y`).
4. Split `X` and `y` into training and test sets.
5. Put `StandardScaler` and `KNeighborsClassifier` in a pipeline and use
   `GridSearchCV` to compare k values on the training data.
6. Fit the pipeline on training data, then evaluate on held-out test data.
7. Save the pipeline with joblib and load it to predict new measurements.

Read the Python files in that order: `data_preparation.py`, `train_model.py`,
then `predict.py`. The complete workflow is **data → split → scale → train →
evaluate → save → predict**.

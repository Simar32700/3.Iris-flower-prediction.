"""Train a classifier and evaluate it on a held-out test set."""
import json

import joblibgit init

import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data_preparation import BASE_DIR, FEATURES, prepare_data


def train_model():
    data = prepare_data()
    X_train, X_test, y_train, y_test = train_test_split(
        data[FEATURES], data["species"], test_size=0.2,
        random_state=42, stratify=data["species"],
    )
    # Fit scaling separately inside each fold; select k without using test data.
    search = GridSearchCV(
        make_pipeline(StandardScaler(), KNeighborsClassifier()),
        {"kneighborsclassifier__n_neighbors": list(range(1, 21))},
        scoring="accuracy",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        refit=True,
    )
    search.fit(X_train, y_train)
    model = search.best_estimator_
    best_k = search.best_params_["kneighborsclassifier__n_neighbors"]
    comparison = pd.DataFrame({
        "k": [params["kneighborsclassifier__n_neighbors"] for params in search.cv_results_["params"]],
        "mean_cv_accuracy": search.cv_results_["mean_test_score"],
        "std_cv_accuracy": search.cv_results_["std_test_score"],
        "rank": search.cv_results_["rank_test_score"],
    })
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(y_test, predictions, zero_division=0)
    labels = model.classes_.tolist()

    models_dir = BASE_DIR / "models"
    results_dir = BASE_DIR / "results"
    models_dir.mkdir(exist_ok=True)
    results_dir.mkdir(exist_ok=True)
    comparison.to_csv(results_dir / "knn_k_comparison.csv", index=False)
    joblib.dump(model, models_dir / "iris_model.joblib")
    metrics = {
        "model": "KNeighborsClassifier", "n_neighbors": best_k,
        "best_cv_accuracy": search.best_score_, "cv_folds": 5,
        "candidate_k_values": list(range(1, 21)),
        "accuracy": accuracy, "training_samples": len(X_train),
        "test_samples": len(X_test), "random_state": 42,
        "classification_report": classification_report(
            y_test, predictions, output_dict=True, zero_division=0
        ),
    }
    (results_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (results_dir / "classification_report.txt").write_text(report, encoding="utf-8")
    pd.DataFrame(
        confusion_matrix(y_test, predictions, labels=labels),
        index=pd.Index(labels, name="actual"), columns=labels,
    ).to_csv(results_dir / "confusion_matrix.csv")
    test_results = X_test.copy()
    test_results["actual_species"] = y_test
    test_results["predicted_species"] = predictions
    test_results.to_csv(results_dir / "test_predictions.csv", index=False)
    print(comparison.to_string(index=False))
    print(f"Selected k: {best_k} (smallest k wins an exact tie)")
    print(f"Cross-validation accuracy: {search.best_score_:.2%}")
    print(f"Test accuracy: {accuracy:.2%}")
    print(report)
    print(f"Model saved to {models_dir / 'iris_model.joblib'}")
    return model


if __name__ == "__main__":
    train_model()

"""Predict an Iris species from four measurements in centimetres."""
import argparse
import math

import joblib
import pandas as pd

from data_preparation import BASE_DIR, FEATURES


def positive_number(value):
    try:
        number = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("Enter a number.") from error
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("Measurements must be finite and greater than zero.")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "measurements", nargs=4, type=positive_number,
        metavar="CM", help="sepal length, sepal width, petal length, petal width",
    )
    args = parser.parse_args()
    model_path = BASE_DIR / "models" / "iris_model.joblib"
    if not model_path.exists():
        parser.error("Model missing. Run: python train_model.py")
    # Load only the model generated locally by this project.
    model = joblib.load(model_path)
    sample = pd.DataFrame([args.measurements], columns=FEATURES)
    print(f"Predicted species: {model.predict(sample)[0]}")
    for species, probability in zip(model.classes_, model.predict_proba(sample)[0]):
        print(f"  {species}: {probability:.2%}")


if __name__ == "__main__":
    main()

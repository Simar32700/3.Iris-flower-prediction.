"""Export scikit-learn's built-in Iris dataset; no download required."""
from pathlib import Path

from sklearn.datasets import load_iris

BASE_DIR = Path(__file__).resolve().parent
FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]


def prepare_data():
    iris = load_iris(as_frame=True)
    frame = iris.data.copy()
    frame.columns = FEATURES
    frame["species"] = iris.target.map(dict(enumerate(iris.target_names)))
    data_dir = BASE_DIR / "data"
    data_dir.mkdir(exist_ok=True)
    frame.to_csv(data_dir / "iris.csv", index=False)
    return frame


if __name__ == "__main__":
    data = prepare_data()
    print(f"Saved {len(data)} flowers to {BASE_DIR / 'data' / 'iris.csv'}")
    print(data.head().to_string(index=False))

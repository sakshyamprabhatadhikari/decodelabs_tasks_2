"""
Data Classification Using AI
============================
A basic supervised-learning project that classifies iris flowers into three
species (setosa, versicolor, virginica) from four measurements.

Steps:
    1. Load and understand the dataset
    2. Split the data into training and testing sets
    3. Train a simple classification algorithm (K-Nearest Neighbors)
    4. Evaluate the model on unseen test data
    5. Use the trained model to predict new samples

Usage:
    python classifier.py

Requires Python 3.8+, pandas and scikit-learn (see requirements.txt).
"""

import pandas as pd
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

# Settings you can change
TEST_SIZE = 0.2      # 20% of the data is kept aside for testing
RANDOM_STATE = 42    # makes the split reproducible (same result every run)
N_NEIGHBORS = 3      # the "K" in K-Nearest Neighbors


def print_header(title):
    """Print a section title so the output is easy to read."""
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def load_data():
    """Load the Iris dataset and return it as a pandas DataFrame.

    Returns:
        df: DataFrame with 4 feature columns, a numeric 'target' column
            and a readable 'species' column
        feature_names: list of the 4 feature column names
        target_names: array of the 3 species names
    """
    iris = load_iris(as_frame=True)
    df = iris.frame.copy()
    df["species"] = df["target"].map(dict(enumerate(iris.target_names)))
    return df, list(iris.feature_names), list(iris.target_names)


def explore_data(df, feature_names):
    """Print basic information so we understand the dataset."""
    print_header("STEP 1: LOAD AND UNDERSTAND THE DATASET")

    print("\nShape (rows, columns):", df.shape)

    print("\nFirst 5 rows:")
    print(df.head().to_string(index=False))

    print("\nFeatures (inputs):")
    for name in feature_names:
        print("  -", name)
    print("Target (output to predict): species")

    print("\nMissing values per column:")
    print(df.isnull().sum().to_string())

    print("\nSummary statistics:")
    print(df[feature_names].describe().round(2).to_string())

    print("\nNumber of samples in each class:")
    print(df["species"].value_counts().to_string())


def split_data(df, feature_names):
    """Split the data into training and testing sets."""
    print_header("STEP 2: SPLIT INTO TRAINING AND TESTING SETS")

    X = df[feature_names]   # input features
    y = df["target"]        # labels we want to predict

    # stratify=y keeps the class proportions equal in both sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    print("\nTotal samples    :", len(df))
    print("Training samples :", len(X_train), "({:.0f}%)".format((1 - TEST_SIZE) * 100))
    print("Testing samples  :", len(X_test), "({:.0f}%)".format(TEST_SIZE * 100))
    return X_train, X_test, y_train, y_test


def train_model(X_train, y_train):
    """Create and train a K-Nearest Neighbors classifier."""
    print_header("STEP 3: TRAIN THE CLASSIFICATION MODEL")

    model = KNeighborsClassifier(n_neighbors=N_NEIGHBORS)
    model.fit(X_train, y_train)

    print("\nAlgorithm: K-Nearest Neighbors (K = {})".format(N_NEIGHBORS))
    print("Model trained successfully on {} samples.".format(len(X_train)))
    return model


def evaluate_model(model, X_test, y_test, target_names):
    """Test the model on unseen data and print the results."""
    print_header("STEP 4: EVALUATE THE MODEL")

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print("\nAccuracy: {:.2f}%".format(accuracy * 100))

    print("\nClassification report:")
    print(classification_report(y_test, y_pred, target_names=target_names, zero_division=0))

    print("Confusion matrix (rows = actual, columns = predicted):")
    matrix = pd.DataFrame(
        confusion_matrix(y_test, y_pred),
        index=target_names,
        columns=target_names,
    )
    print(matrix.to_string())
    return accuracy


def predict_new_samples(model, feature_names, target_names):
    """Use the trained model to classify brand-new flowers."""
    print_header("STEP 5: PREDICT NEW SAMPLES")

    # Each row: sepal length, sepal width, petal length, petal width (cm)
    new_flowers = pd.DataFrame(
        [
            [5.1, 3.5, 1.4, 0.2],
            [6.0, 2.9, 4.5, 1.5],
            [6.9, 3.1, 5.4, 2.1],
        ],
        columns=feature_names,
    )

    predictions = model.predict(new_flowers)
    print()
    for row, label in zip(new_flowers.values, predictions):
        print("Measurements {} -> predicted species: {}".format(row.tolist(), target_names[label]))


def main():
    df, feature_names, target_names = load_data()
    explore_data(df, feature_names)
    X_train, X_test, y_train, y_test = split_data(df, feature_names)
    model = train_model(X_train, y_train)
    evaluate_model(model, X_test, y_test, target_names)
    predict_new_samples(model, feature_names, target_names)
    print("\nDone.")


if __name__ == "__main__":
    main()

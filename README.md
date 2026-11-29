# Data Classification Using AI

A beginner-friendly supervised learning project that builds a basic classification model on a small dataset. The program loads the famous **Iris dataset**, splits it into training and testing sets, trains a **K-Nearest Neighbors (KNN)** classifier, and measures how well the model predicts the species of iris flowers.

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Dataset](#dataset)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Sample Output](#sample-output)
- [How It Works](#how-it-works)
- [Project Structure](#project-structure)
- [Customizing the Project](#customizing-the-project)
- [Key Skills Demonstrated](#key-skills-demonstrated)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)
- [License](#license)

## Overview

Classification is a type of **supervised learning**: the model learns from examples that already have the correct answer (a label), then predicts the label for new, unseen examples.

In this project:

- **Input (features):** four flower measurements in centimetres
- **Output (label):** the iris species: *setosa*, *versicolor* or *virginica*
- **Algorithm:** K-Nearest Neighbors (K = 3)

## Features

- Loads a built-in dataset into a pandas DataFrame (no download or CSV file needed)
- Explores the data: shape, first rows, missing values, summary statistics and class counts
- Splits data into **80% training** and **20% testing** sets
- Uses **stratified splitting**, so every species is equally represented in both sets
- Trains a KNN classifier with scikit-learn
- Evaluates the model with accuracy, a classification report and a confusion matrix
- Predicts the species of new flower measurements
- Reproducible results (fixed random seed)

## Dataset

The project uses the **Iris dataset**, which ships with scikit-learn.

| Property | Value |
|----------|-------|
| Samples | 150 |
| Features | 4 (sepal length, sepal width, petal length, petal width, all in cm) |
| Classes | 3 (setosa, versicolor, virginica) |
| Samples per class | 50 |
| Missing values | None |

## Requirements

- Python 3.8 or newer
- pandas
- scikit-learn

Check your Python version:

```bash
python --version
```

## Installation

1. Clone this repository:

   ```bash
   git clone https://github.com/<your-username>/data-classification.git
   ```

2. Move into the project folder:

   ```bash
   cd data-classification
   ```

3. (Optional) Create and activate a virtual environment:

   ```bash
   python -m venv venv

   # Windows
   venv\Scripts\activate

   # macOS / Linux
   source venv/bin/activate
   ```

4. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

## Usage

Run the program:

```bash
python classifier.py
```

On some systems you may need to use `python3` instead:

```bash
python3 classifier.py
```

## Sample Output

The output below is shortened. The full program prints all five steps.

```text
============================================================
STEP 1: LOAD AND UNDERSTAND THE DATASET
============================================================

Shape (rows, columns): (150, 6)

First 5 rows:
 sepal length (cm)  sepal width (cm)  petal length (cm)  petal width (cm)  target species
               5.1               3.5                1.4               0.2       0  setosa
               4.9               3.0                1.4               0.2       0  setosa
               4.7               3.2                1.3               0.2       0  setosa
               4.6               3.1                1.5               0.2       0  setosa
               5.0               3.6                1.4               0.2       0  setosa

============================================================
STEP 2: SPLIT INTO TRAINING AND TESTING SETS
============================================================

Total samples    : 150
Training samples : 120 (80%)
Testing samples  : 30 (20%)

============================================================
STEP 3: TRAIN THE CLASSIFICATION MODEL
============================================================

Algorithm: K-Nearest Neighbors (K = 3)
Model trained successfully on 120 samples.

============================================================
STEP 4: EVALUATE THE MODEL
============================================================

Accuracy: 100.00%

Confusion matrix (rows = actual, columns = predicted):
            setosa  versicolor  virginica
setosa          10           0          0
versicolor       0          10          0
virginica        0           0         10

============================================================
STEP 5: PREDICT NEW SAMPLES
============================================================

Measurements [5.1, 3.5, 1.4, 0.2] -> predicted species: setosa
Measurements [6.0, 2.9, 4.5, 1.5] -> predicted species: versicolor
Measurements [6.9, 3.1, 5.4, 2.1] -> predicted species: virginica
```

## How It Works

1. **Load the data**: `load_iris()` returns the dataset as a pandas DataFrame, and a readable `species` column is added.
2. **Understand the data**: the program prints the shape, sample rows, missing values, summary statistics and the number of samples per class.
3. **Split the data**: `train_test_split()` divides the data into 80% for training and 20% for testing. The test set is never shown to the model during training.
4. **Train the model**: `KNeighborsClassifier.fit()` stores the training data. To classify a new flower, KNN finds the 3 closest training flowers and picks the most common species among them.
5. **Evaluate the model**: predictions on the test set are compared with the true labels.
6. **Predict new samples**: the trained model classifies measurements it has never seen.

```text
Dataset -> Explore -> Train/Test Split -> Train KNN -> Evaluate -> Predict
```

### Evaluation terms

| Term | Meaning |
|------|---------|
| Accuracy | Percentage of test samples classified correctly |
| Precision | Of all flowers predicted as a species, how many really were that species |
| Recall | Of all flowers of a species, how many the model found |
| F1-score | Balance between precision and recall |
| Confusion matrix | Table of actual vs predicted classes, showing which classes get mixed up |

## Project Structure

```text
data-classification/
├── classifier.py       # Main program
├── requirements.txt    # Python dependencies
└── README.md           # Project documentation
```

## Customizing the Project

All settings are constants at the top of `classifier.py`:

```python
TEST_SIZE = 0.2      # fraction of data used for testing
RANDOM_STATE = 42    # change this to get a different split
N_NEIGHBORS = 3      # the K in K-Nearest Neighbors
```

**Try a different algorithm.** Replace the import and the model line, for example with a Decision Tree:

```python
from sklearn.tree import DecisionTreeClassifier

model = DecisionTreeClassifier(random_state=RANDOM_STATE)
```

## Key Skills Demonstrated

- **Data handling:** loading, inspecting and summarizing data with pandas
- **Supervised learning basics:** features, labels, training and testing
- **Model training:** fitting a classifier with scikit-learn
- **Model evaluation:** accuracy, precision, recall, F1-score and confusion matrix
- **Clean code:** small functions, comments and reproducible results

## Limitations

- The Iris dataset is small and very easy to classify, so 100% accuracy is not typical of real-world data.
- The test set has only 30 samples, so the accuracy score can change noticeably with a different random split.
- Only one algorithm and one train/test split are used (no cross-validation or hyperparameter tuning).
- KNN is sensitive to feature scaling. This does not matter much here because all four features use the same unit (cm).

## Future Improvements

- Compare several algorithms (Logistic Regression, Decision Tree, SVM)
- Use cross-validation for a more reliable accuracy estimate
- Find the best value of K automatically
- Add charts such as a pair plot and a confusion matrix heatmap
- Load a dataset from a CSV file
- Accept flower measurements typed in by the user

## License

This project is licensed under the MIT License. Feel free to use and modify it.

## Author

**Sakshyam Prabhat Adhikari**
GitHub: [@sakshyamprabhatadhikari](https://github.com/sakshyamprabhatadhikari)

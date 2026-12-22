# Run once: python train_model.py
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).parent
FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]

df = pd.read_csv(ROOT / "data" / "train.csv")

# text columns -> 0/1 columns
X = pd.get_dummies(df[FEATURES], columns=["Sex", "Embarked"], dtype=int)
y = df["Survived"]

# 80% to learn, 20% to test, same survival mix in both
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

# fill missing Age with the median of the TRAINING rows only
age_median = X_train["Age"].median()
X_train = X_train.fillna({"Age": age_median})
X_test = X_test.fillna({"Age": age_median})

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, y_pred):.3f}")
print("Confusion matrix (rows = actual, columns = predicted):")
print(confusion_matrix(y_test, y_pred))

(ROOT / "models").mkdir(exist_ok=True)
joblib.dump(model, ROOT / "models" / "titanic.joblib")
print("Saved models/titanic.joblib")

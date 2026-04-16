import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import learning_curve, StratifiedKFold
from sklearn.linear_model import LogisticRegression

df = pd.read_csv("data/telecom_churn.csv")
df.columns = df.columns.str.strip()

target_col = "churned"

X = df.drop(target_col, axis=1)
y = df[target_col]

if y.dtype == "object":
    y = y.astype(str).str.strip().str.lower().map({
        "yes": 1,
        "no": 0,
        "true": 1,
        "false": 0
    })

num_cols = X.select_dtypes(include=["int64", "float64"]).columns
cat_cols = X.select_dtypes(include=["object", "category", "bool"]).columns

num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

cat_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", num_pipeline, num_cols),
    ("cat", cat_pipeline, cat_cols)
])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

def get_learning_curve_scores(model, X, y, cv):
    train_sizes, train_scores, val_scores = learning_curve(
        model,
        X,
        y,
        cv=cv,
        scoring="roc_auc",
        train_sizes=np.linspace(0.1, 1.0, 6),
        n_jobs=-1
    )

    train_mean = train_scores.mean(axis=1)
    train_std = train_scores.std(axis=1)

    val_mean = val_scores.mean(axis=1)
    val_std = val_scores.std(axis=1)

    return train_sizes, train_mean, train_std, val_mean, val_std

model_c10 = Pipeline([
    ("prep", preprocessor),
    ("clf", LogisticRegression(
        C=10,
        max_iter=2000,
        class_weight="balanced",
        solver="liblinear"
    ))
])

model_c01 = Pipeline([
    ("prep", preprocessor),
    ("clf", LogisticRegression(
        C=0.1,
        max_iter=2000,
        class_weight="balanced",
        solver="liblinear"
    ))
])

train_sizes_1, train_mean_1, train_std_1, val_mean_1, val_std_1 = get_learning_curve_scores(
    model_c10, X, y, cv
)

train_sizes_2, train_mean_2, train_std_2, val_mean_2, val_std_2 = get_learning_curve_scores(
    model_c01, X, y, cv
)

plt.figure(figsize=(12, 7))

plt.plot(train_sizes_1, train_mean_1, "o--", label="C=10 Training")
plt.fill_between(train_sizes_1, train_mean_1 - train_std_1, train_mean_1 + train_std_1, alpha=0.15)

plt.plot(train_sizes_1, val_mean_1, "o-", label="C=10 Validation")
plt.fill_between(train_sizes_1, val_mean_1 - val_std_1, val_mean_1 + val_std_1, alpha=0.15)

plt.plot(train_sizes_2, train_mean_2, "s--", label="C=0.1 Training")
plt.fill_between(train_sizes_2, train_mean_2 - train_std_2, train_mean_2 + train_std_2, alpha=0.15)

plt.plot(train_sizes_2, val_mean_2, "s-", label="C=0.1 Validation")
plt.fill_between(train_sizes_2, val_mean_2 - val_std_2, val_mean_2 + val_std_2, alpha=0.15)

plt.xlabel("Training Size")
plt.ylabel("ROC-AUC")
plt.title("Learning Curve Comparison - Logistic Regression")
plt.legend()
plt.grid()

plt.savefig("learning_curve_comparison.png", dpi=300)
plt.show()

print("C=10 Validation Mean:", np.round(val_mean_1, 4))
print("C=0.1 Validation Mean:", np.round(val_mean_2, 4))
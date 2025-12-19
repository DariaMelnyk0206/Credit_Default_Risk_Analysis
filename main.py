import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder
from sklearn.feature_selection import VarianceThreshold
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

import lightgbm as lgb

# Відкриваємо дані
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

os.makedirs(OUTPUT_DIR, exist_ok=True)

TRAIN_PATH = os.path.join(DATA_DIR, "application_train.csv")
TEST_PATH = os.path.join(DATA_DIR, "application_test.csv")

train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

# Кількість рядків і колонок
print(f"Train shape: {train_df.shape}")
print(f"Test shape: {test_df.shape}")

# Знаходимо та аналізуємо пропуски
def missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    missing_ratio = df.isnull().mean()
    summary = pd.DataFrame({
        "Кількість пропусків": df.isnull().sum(),
        "Частка, %": (missing_ratio * 100).round(2)
    })
    return summary[summary["Кількість пропусків"] > 0].sort_values("Частка, %", ascending=False)

train_missing = missing_summary(train_df)
test_missing = missing_summary(test_df)

print("\nMissing values (train):")
print(train_missing.head(10))
print("\nMissing values (test):")
print(test_missing.head(10))

# Знаходимо дублікати
print(f"\nTrain duplicates: {train_df.duplicated().sum()}")
print(f"Test duplicates: {test_df.duplicated().sum()}")

# Приберемо TARGET і SK_ID_CURR з розгляду
common_cols = [
    c for c in train_df.columns
    if c in test_df.columns and c not in ["TARGET", "SK_ID_CURR"]
]

train_common = train_df[common_cols].copy()
test_common = test_df[common_cols].copy()

# Приберемо колонки де у train >50% пропусків
cols_to_drop = [
    c for c in common_cols
    if c in train_missing.index
    and train_missing.loc[c, "Частка, %"] > 50
    and test_missing.loc[c, "Частка, %"] > 50
]

if cols_to_drop:
    print(f"\nDropped {len(cols_to_drop)} columns with many missings")
    train_common.drop(columns=cols_to_drop, inplace=True)
    test_common.drop(columns=cols_to_drop, inplace=True)

# Аналіз типів змінних(Числові та категоріальні)
num_cols = train_common.select_dtypes(include=np.number).columns.tolist()
cat_cols = train_common.select_dtypes(include="object").columns.tolist()

# Виділимо булеві серед числових
bool_cols = [
    c for c in num_cols
    if train_common[c].dropna().nunique() == 2
    and set(train_common[c].dropna().unique()).issubset({0, 1})
]

num_cols = [c for c in num_cols if c not in bool_cols]

print(f"\nBool ({len(bool_cols)}): {bool_cols}")
print(f"Numeric ({len(num_cols)}): {len(num_cols)}")
print(f"Categorical ({len(cat_cols)}): {len(cat_cols)}")

# Заповнення пропусків
for df in [train_common, test_common]:
    df[num_cols] = df[num_cols].fillna(df[num_cols].mean())
    df[cat_cols] = df[cat_cols].fillna(df[cat_cols].mode().iloc[0])
    df[bool_cols] = df[bool_cols].fillna(df[bool_cols].mode().iloc[0]).astype(bool)

# Аналіз числових змінних
sns.set(style="whitegrid")

def plot_numeric(df, cols):
    cols_per_row = 5
    n_rows = int(np.ceil(len(cols) / cols_per_row))
    plt.figure(figsize=(20, 4 * n_rows))
    for i, col in enumerate(cols):
        plt.subplot(n_rows, cols_per_row, i + 1)
        sns.histplot(df[col], bins=30, kde=True)
        plt.title(col)
    plt.tight_layout()
    plt.show()

# Аналіз категоріальних змінних
def plot_categorical(df, cols):
    cols_per_row = 5
    n_rows = int(np.ceil(len(cols) / cols_per_row))
    plt.figure(figsize=(20, 4 * n_rows))
    for i, col in enumerate(cols):
        plt.subplot(n_rows, cols_per_row, i + 1)
        sns.countplot(
            x=df[col],
            order=df[col].value_counts().index[:10],
            palette="crest"
        )
        plt.xticks(rotation=45)
        plt.title(col)
    plt.tight_layout()
    plt.show()

# Аналіз булевих змінних
def plot_boolean(df, cols):
    cols_per_row = 5
    n_rows = int(np.ceil(len(cols) / cols_per_row))
    plt.figure(figsize=(20, 4 * n_rows))
    for i, col in enumerate(cols):
        plt.subplot(n_rows, cols_per_row, i + 1)
        sns.countplot(x=df[col], palette="pastel")
        plt.title(col)
    plt.tight_layout()
    plt.show()

plot_numeric(train_common, num_cols)
plot_categorical(train_common, cat_cols)
plot_boolean(train_common, bool_cols)

train_common["TARGET"] = train_df["TARGET"]

X = train_common.drop(columns="TARGET")
y = train_common["TARGET"]

X_enc = X.copy()
test_enc = test_common.copy()

# Label Encoding(використаємо тільки для аналізу)
label_encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    all_vals = pd.concat([X[col], test_common[col]]).astype(str)
    le.fit(all_vals)
    X_enc[col] = le.transform(X[col].astype(str))
    test_enc[col] = le.transform(test_common[col].astype(str))
    label_encoders[col] = le

# VarianceThreshold для видалення квазі-констант
selector = VarianceThreshold(0.001)
selector.fit(X_enc)

low_var_cols = X_enc.columns[~selector.get_support()]
print(f"\nLow variance features dropped: {len(low_var_cols)}")

X_enc.drop(columns=low_var_cols, inplace=True)
test_enc.drop(columns=low_var_cols, inplace=True)

# Коефіцієнт кореляції рангу Спірмена
corr = pd.concat([X_enc, y], axis=1).corr(method="spearman")

plt.figure(figsize=(14, 8))
sns.heatmap(corr, cmap="RdBu_r", center=0)
plt.title("Spearman Correlation")
plt.show()

# Видалення сильно корельованих ознак
def drop_high_corr(df, threshold=0.85):
    corr = df.corr(method="spearman").abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = [c for c in upper.columns if any(upper[c] > threshold)]
    print(f"Dropped highly correlated: {len(to_drop)}")
    return df.drop(columns=to_drop)


X_enc = drop_high_corr(X_enc)
selected_features = X_enc.columns.tolist()
print(f"\nSelected features: {len(selected_features)}")

# Повернемось до Label Encoding, видаливши рядки з аналізу
X = X[selected_features]
test_data = test_common[selected_features]

cat_features = [c for c in cat_cols if c in X.columns]

for c in cat_features:
    X[c] = X[c].astype("category")
    test_data[c] = test_data[c].astype("category")

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

params = {
    "objective": "binary",
    "metric": "auc",
    "learning_rate": 0.05,
    "num_leaves": 16,
    "feature_fraction": 0.6,
    "bagging_fraction": 0.6,
    "bagging_freq": 5,
    "lambda_l1": 0.1,
    "lambda_l2": 5,
    "random_state": 42,
    "verbosity": -1
}

model = lgb.train(
    params,
    lgb.Dataset(X_train, label=y_train, categorical_feature=cat_features),
    valid_sets=[
        lgb.Dataset(X_train, label=y_train),
        lgb.Dataset(X_val, label=y_val)
    ],
    valid_names=["train", "val"],
    num_boost_round=500,
    callbacks=[
        lgb.early_stopping(50),
        lgb.log_evaluation(50)
    ]
)

y_val_pred = model.predict(X_val, num_iteration=model.best_iteration)
roc = roc_auc_score(y_val, y_val_pred)
print(f"\nValidation ROC-AUC: {roc:.4f}")

# Submission
y_test_pred = model.predict(test_data, num_iteration=model.best_iteration)

submission = pd.DataFrame({
    "SK_ID_CURR": test_df["SK_ID_CURR"],
    "TARGET": y_test_pred
})

submission_path = os.path.join(OUTPUT_DIR, "submission.csv")
submission.to_csv(submission_path, index=False)

print("\nSubmission saved to:", submission_path)
print(submission.head())
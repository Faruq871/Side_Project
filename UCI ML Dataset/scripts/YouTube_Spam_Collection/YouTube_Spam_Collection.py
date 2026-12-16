import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, classification_report, confusion_matrix

DATASET_NAME = 'YouTube Spam Collection'
TARGET_HINT = 'CLASS'
PLOT_FILE = 'eda_YouTube_Spam_Collection.png'

dataset = fetch_ucirepo(id=380)
X_raw = dataset.data.features.copy()
y_raw = dataset.data.targets.copy() if dataset.data.targets is not None else pd.DataFrame()
df = pd.concat([X_raw, y_raw], axis=1)
df.columns = [str(c).strip() for c in df.columns]
df = df.loc[:, ~df.columns.duplicated()]

TARGET_COL = TARGET_HINT if TARGET_HINT in df.columns else df.columns[-1]
TEXT_COL = "CONTENT" if "CONTENT" in df.columns else df.select_dtypes(include=["object"]).columns[0]
df = df.dropna(subset=[TEXT_COL, TARGET_COL]).drop_duplicates(subset=[TEXT_COL, TARGET_COL])
df["char_len"] = df[TEXT_COL].astype(str).str.len()
df["word_count"] = df[TEXT_COL].astype(str).str.split().str.len()

print(f"Dataset: {DATASET_NAME} | Shape: {df.shape} | Text: {TEXT_COL} | Target: {TARGET_COL}")
print("\nTarget Distribution:")
print(df[TARGET_COL].value_counts())
print("\nText Length Summary:")
print(df[["char_len", "word_count"]].describe().round(2))

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
df[TARGET_COL].value_counts().plot(kind="bar", ax=axes[0], color="#4C72B0")
axes[0].set_title(f"Target Distribution: {TARGET_COL}")
sns.boxplot(data=df, x=TARGET_COL, y="word_count", ax=axes[1])
axes[1].set_title("Word Count by Class")
plt.tight_layout()
plt.savefig(PLOT_FILE, dpi=150)
plt.close()

X_train, X_test, y_train, y_test = train_test_split(df[TEXT_COL].astype(str), df[TARGET_COL], test_size=0.2, random_state=42, stratify=df[TARGET_COL])
vec = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), stop_words="english")
X_tr_vec = vec.fit_transform(X_train)
X_te_vec = vec.transform(X_test)

models = {
    "Multinomial Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "MLP Neural Net (DL)": MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, early_stopping=True, random_state=42),
}

results = []
best_model = None
best_f1 = -1.0
for name, clf in models.items():
    clf.fit(X_tr_vec, y_train)
    preds = clf.predict(X_te_vec)
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average="weighted")
    auc = roc_auc_score(y_test, clf.predict_proba(X_te_vec)[:, 1]) if hasattr(clf, "predict_proba") else np.nan
    results.append({"Model": name, "Accuracy": acc, "Weighted_F1": f1, "ROC_AUC": auc})
    if f1 > best_f1:
        best_f1 = f1
        best_model = clf

print("\nNLP Model Comparison:")
print(pd.DataFrame(results).set_index("Model").round(4))
print("\nBest Model Classification Report:")
print(classification_report(y_test, best_model.predict(X_te_vec)))
print("Confusion Matrix:")
print(confusion_matrix(y_test, best_model.predict(X_te_vec)))

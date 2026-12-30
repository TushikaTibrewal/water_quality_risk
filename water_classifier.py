
# ============================================================
# WATER QUALITY CLASSIFIER - ONE PAGE GRAPHICAL DASHBOARD
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score
)

from sklearn.inspection import permutation_importance


# ============================================================
# 1. LOAD DATA
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "water_potability.csv")

df = pd.read_csv(CSV_PATH)

if "Potability" not in df.columns:
    raise ValueError("Dataset must contain a Potability column.")

features = [c for c in df.columns if c != "Potability"]

for col in features:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=["Potability"]).copy()

if not set(df["Potability"].unique()).issubset({0, 1}):
    raise ValueError("Potability must contain only 0 and 1.")

df["Potability"] = df["Potability"].astype(int)

X = df[features]
y = df["Potability"]

sns.set_theme(style="whitegrid", context="notebook")

# ============================================================
# 2. TRAIN MODEL
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))
])

print("Training Random Forest...")
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
class_1_idx = list(model.classes_).index(1)
y_prob = model.predict_proba(X_test)[:, class_1_idx]

accuracy = accuracy_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_prob)
ap = average_precision_score(y_test, y_prob)

print(f"\nAccuracy: {accuracy:.4f}")
print(f"ROC-AUC: {auc:.4f}")
print(f"Average precision: {ap:.4f}")
print("\nClassification report:")
print(classification_report(y_test, y_pred, zero_division=0))

# ============================================================
# 3. PREPARE GRAPHICAL ANALYSIS
# ============================================================

corr = df.corr(numeric_only=True)

# Missing values
missing = df[features].isnull().sum()
missing = missing[missing > 0].sort_values(ascending=False)

# Correlation with target
target_corr = corr["Potability"].drop("Potability").sort_values()

# ROC
fpr, tpr, _ = roc_curve(y_test, y_prob)

# Precision-recall
precision, recall, _ = precision_recall_curve(y_test, y_prob)

# Classification metrics
report = classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    output_dict=True,
    zero_division=0
)

metric_names = ["Precision", "Recall", "F1-score"]
class0_metrics = [
    report["0"]["precision"],
    report["0"]["recall"],
    report["0"]["f1-score"]
]
class1_metrics = [
    report["1"]["precision"],
    report["1"]["recall"],
    report["1"]["f1-score"]
]

# Permutation importance
print("Calculating feature importance...")

importance = permutation_importance(
    model,
    X_test,
    y_test,
    n_repeats=5,
    random_state=42,
    scoring="roc_auc",
    n_jobs=-1
)

importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": importance.importances_mean
}).sort_values("Importance", ascending=True)

# PCA: fit preprocessing on training data only
pca_imputer = SimpleImputer(strategy="median")
pca_scaler = StandardScaler()

X_train_imp = pca_imputer.fit_transform(X_train)
X_test_imp = pca_imputer.transform(X_test)

X_train_scaled = pca_scaler.fit_transform(X_train_imp)
X_test_scaled = pca_scaler.transform(X_test_imp)

X_all_scaled = np.vstack([X_train_scaled, X_test_scaled])
y_all = np.concatenate([
    y_train.to_numpy(),
    y_test.to_numpy()
])

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_all_scaled)

explained = pca.explained_variance_ratio_.sum() * 100

# ============================================================
# 4. CREATE ONE LARGE DASHBOARD
# ============================================================

# 5 rows x 4 columns = 20 panels
fig, axes = plt.subplots(
    5, 4,
    figsize=(26, 30),
    constrained_layout=True
)

axes = axes.flatten()

fig.suptitle(
    "WATER QUALITY ANALYSIS & CLASSIFICATION DASHBOARD",
    fontsize=23,
    fontweight="bold"
)

# ------------------------------------------------------------
# GRAPH 1: POTABILITY DISTRIBUTION
# ------------------------------------------------------------

sns.countplot(
    data=df,
    x="Potability",
    hue="Potability",
    palette=["#E76F51", "#2A9D8F"],
    legend=False,
    ax=axes[0]
)

axes[0].set_title("1. Potability Distribution")
axes[0].set_xlabel("Class (0 = No, 1 = Yes)")
axes[0].set_ylabel("Sample Count")

# ------------------------------------------------------------
# GRAPH 2: MISSING VALUES
# ------------------------------------------------------------

if not missing.empty:
    sns.barplot(
        x=missing.values,
        y=missing.index,
        color="steelblue",
        ax=axes[1]
    )
    axes[1].set_title("2. Missing Values")
    axes[1].set_xlabel("Missing Count")
    axes[1].set_ylabel("Feature")
else:
    axes[1].text(
        0.5, 0.5, "No missing feature values",
        ha="center", va="center",
        transform=axes[1].transAxes
    )
    axes[1].set_title("2. Missing Values")

# ------------------------------------------------------------
# GRAPH 3: CORRELATION HEATMAP
# ------------------------------------------------------------

sns.heatmap(
    corr,
    cmap="coolwarm",
    center=0,
    annot=True,
    fmt=".1f",
    annot_kws={"size": 6},
    cbar=False,
    ax=axes[2]
)

axes[2].set_title("3. Correlation Heatmap")
axes[2].tick_params(labelsize=6)

# ------------------------------------------------------------
# GRAPHS 4-12: NINE FEATURE DISTRIBUTIONS
# ------------------------------------------------------------

for i, col in enumerate(features):
    ax = axes[3 + i]

    sns.histplot(
        data=df,
        x=col,
        hue="Potability",
        stat="density",
        common_norm=False,
        element="step",
        kde=True,
        legend=False,
        ax=ax
    )

    ax.set_title(f"Distribution: {col}", fontsize=10)
    ax.set_xlabel(col, fontsize=8)
    ax.set_ylabel("Density", fontsize=8)
    ax.tick_params(labelsize=7)

# ------------------------------------------------------------
# GRAPH 13: STANDARDIZED BOXPLOTS
# ------------------------------------------------------------

# Standardize only for this combined visualization.
# The actual Random Forest uses the original feature scales.
box_imputer = SimpleImputer(strategy="median")
X_box = box_imputer.fit_transform(X)

X_box_scaled = StandardScaler().fit_transform(X_box)

box_df = pd.DataFrame(
    X_box_scaled,
    columns=features
)

box_df["Potability"] = y.to_numpy()

box_long = box_df.melt(
    id_vars="Potability",
    var_name="Feature",
    value_name="Standardized Value"
)

sns.boxplot(
    data=box_long,
    x="Feature",
    y="Standardized Value",
    hue="Potability",
    showfliers=False,
    ax=axes[12]
)

axes[12].set_title("13. Standardized Feature Boxplots")
axes[12].tick_params(axis="x", rotation=70, labelsize=7)
axes[12].set_xlabel("")
axes[12].set_ylabel("Standardized Value")
axes[12].legend(title="Class", fontsize=7)

# ------------------------------------------------------------
# GRAPH 14: CORRELATION WITH POTABILITY
# ------------------------------------------------------------

sns.barplot(
    x=target_corr.values,
    y=target_corr.index,
    color="steelblue",
    ax=axes[13]
)

axes[13].axvline(0, color="black", linewidth=0.8)
axes[13].set_title("14. Feature Correlation with Potability")
axes[13].set_xlabel("Pearson Correlation")
axes[13].set_ylabel("")

# ------------------------------------------------------------
# GRAPH 15: CONFUSION MATRIX
# ------------------------------------------------------------

ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    labels=[0, 1],
    display_labels=["Non-potable", "Potable"],
    cmap="Blues",
    values_format="d",
    colorbar=False,
    ax=axes[14]
)

axes[14].set_title("15. Confusion Matrix")
axes[14].tick_params(labelsize=8)

# ------------------------------------------------------------
# GRAPH 16: ROC CURVE
# ------------------------------------------------------------

axes[15].plot(
    fpr, tpr,
    label=f"Random Forest (AUC={auc:.3f})"
)

axes[15].plot(
    [0, 1], [0, 1],
    linestyle="--",
    color="gray",
    label="Chance"
)

axes[15].set_title("16. ROC Curve")
axes[15].set_xlabel("False Positive Rate")
axes[15].set_ylabel("True Positive Rate")
axes[15].legend(fontsize=8)

# ------------------------------------------------------------
# GRAPH 17: PRECISION-RECALL CURVE
# ------------------------------------------------------------

axes[16].plot(
    recall,
    precision,
    label=f"Average Precision={ap:.3f}"
)

axes[16].axhline(
    y_test.mean(),
    linestyle="--",
    color="gray",
    label="Class prevalence"
)

axes[16].set_title("17. Precision-Recall Curve")
axes[16].set_xlabel("Recall")
axes[16].set_ylabel("Precision")
axes[16].legend(fontsize=8)

# ------------------------------------------------------------
# GRAPH 18: CLASSIFICATION METRICS
# ------------------------------------------------------------

x_pos = np.arange(len(metric_names))
width = 0.35

axes[17].bar(
    x_pos - width / 2,
    class0_metrics,
    width,
    label="Class 0"
)

axes[17].bar(
    x_pos + width / 2,
    class1_metrics,
    width,
    label="Class 1"
)

axes[17].set_xticks(x_pos)
axes[17].set_xticklabels(metric_names)
axes[17].set_ylim(0, 1)
axes[17].set_title("18. Class-wise Metrics")
axes[17].set_ylabel("Score")
axes[17].legend(fontsize=8)

# ------------------------------------------------------------
# GRAPH 19: PERMUTATION FEATURE IMPORTANCE
# ------------------------------------------------------------

sns.barplot(
    data=importance_df,
    x="Importance",
    y="Feature",
    color="steelblue",
    ax=axes[18]
)

axes[18].set_title("19. Permutation Feature Importance")
axes[18].set_xlabel("Decrease in ROC-AUC")
axes[18].set_ylabel("")

# ------------------------------------------------------------
# GRAPH 20: PCA
# ------------------------------------------------------------

pca_df = pd.DataFrame({
    "PC1": X_pca[:, 0],
    "PC2": X_pca[:, 1],
    "Potability": y_all
})

sns.scatterplot(
    data=pca_df,
    x="PC1",
    y="PC2",
    hue="Potability",
    palette={0: "#E76F51", 1: "#2A9D8F"},
    alpha=0.6,
    s=12,
    legend="brief",
    ax=axes[19]
)

axes[19].set_title(f"20. PCA ({explained:.1f}% Variance Explained)")
axes[19].legend(fontsize=8, title="Class")

# ============================================================
# 5. FINAL FORMATTING AND SAVE
# ============================================================

# Consistent tick labels
for ax in axes:
    ax.tick_params(axis="both", labelsize=7)

# Export as a single high-resolution image
png_path = os.path.join(
    BASE_DIR,
    "water_quality_dashboard.png"
)

pdf_path = os.path.join(
    BASE_DIR,
    "water_quality_dashboard.pdf"
)

fig.savefig(
    png_path,
    dpi=250,
    bbox_inches="tight"
)

# A single-page PDF
fig.savefig(
    pdf_path,
    format="pdf",
    bbox_inches="tight"
)

print("\nDashboard saved:")
print(png_path)
print(pdf_path)

plt.show()

"""
Script pour générer les figures du notebook naif_bays_scikit-learn.ipynb
Analyse de sentiments arabe avec ComplementNB et TF-IDF

Usage:
    python generate_figures_sklearn_nb.py

Output (dans outputs/):
    - confusion_matrix_sklearn_nb.png   : Matrice de confusion
    - top_ngrams_features.png           : Top N-grammes positifs/négatifs
    - sklearn_nb_metrics.png            : Métriques de performance
"""

import pandas as pd
import numpy as np
from pathlib import Path
import re
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             confusion_matrix, ConfusionMatrixDisplay, classification_report)
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline

# Configuration
plt.style.use("seaborn-v0_8")
sns.set_palette("viridis")
DATA_DIR = Path("../data")
OUTPUT_DIR = Path("outputs")

# Créer le dossier de sortie
OUTPUT_DIR.mkdir(exist_ok=True)

print("=" * 60)
print("Génération des figures - Scikit-learn Naive Bayes")
print("=" * 60)

# ==============================================================================
# 1. Chargement des données
# ==============================================================================
print("\n[1/5] Chargement des données...")

def read_file_with_encoding(file_path):
    encodings = ['utf-8', 'windows-1256', 'iso-8859-6', 'cp1256', 'latin-1']
    for encoding in encodings:
        try:
            with open(file_path, "r", encoding=encoding) as f:
                return f.read().strip()
        except UnicodeDecodeError:
            continue
    with open(file_path, "r", encoding='utf-8', errors='ignore') as f:
        return f.read().strip()

texts, labels = [], []

for file_path in (DATA_DIR / "Positive").glob("*.txt"):
    text = read_file_with_encoding(file_path)
    if text:
        texts.append(text)
        labels.append(1)

for file_path in (DATA_DIR / "Negative").glob("*.txt"):
    text = read_file_with_encoding(file_path)
    if text:
        texts.append(text)
        labels.append(0)

raw_df = pd.DataFrame({"text": texts, "label": labels})
print(f"  ✓ Chargé {len(raw_df)} avis ({sum(raw_df['label']==1)} positifs, {sum(raw_df['label']==0)} négatifs)")

# ==============================================================================
# 2. Prétraitement
# ==============================================================================
print("\n[2/5] Prétraitement du texte arabe...")

arabic_diacritics = re.compile(r"[\u0617-\u061A\u064B-\u0652]")
stopwords = {
    "من", "إلى", "على", "عن", "في", "هذا", "هذه", "كان", "كانت",
    "هناك", "أنا", "هو", "هي", "الى", "ما", "لم", "لن", "كل", "قد",
    "مع", "أن", "إن", "لكن", "كما", "لأن", "او", "أي"
}
arabic_letter_map = {
    "أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ؤ": "و", "ئ": "ي", "ة": "ه"
}

def normalize_text(text: str) -> str:
    text = str(text).lower()
    text = arabic_diacritics.sub("", text)
    text = re.sub(r"ـ", "", text)
    for src, dst in arabic_letter_map.items():
        text = text.replace(src, dst)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\d+", " ", text)
    tokens = [tok for tok in text.split() if tok not in stopwords]
    return " ".join(tokens)

raw_df["clean_text"] = raw_df["text"].apply(normalize_text)
print("  ✓ Prétraitement terminé")

# ==============================================================================
# 3. Entraînement du modèle
# ==============================================================================
print("\n[3/5] Entraînement du modèle ComplementNB...")

X = raw_df["clean_text"].values
y = raw_df["label"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)

nb_pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 3), max_features=15000)),
    ("nb", ComplementNB(alpha=0.5))
])

nb_pipeline.fit(X_train, y_train)
y_pred = nb_pipeline.predict(X_test)

# Métriques
acc = accuracy_score(y_test, y_pred)
precision, recall, f1, _ = precision_recall_fscore_support(
    y_test, y_pred, average="weighted", zero_division=0
)

print(f"  ✓ Accuracy: {acc:.4f}, F1: {f1:.4f}")

# ==============================================================================
# 4. Figure 1 : Matrice de confusion
# ==============================================================================
print("\n[4/5] Génération des figures...")

# Matrice de confusion
fig, ax = plt.subplots(figsize=(8, 6))
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(cm, display_labels=["Négatif", "Positif"])
disp.plot(ax=ax, cmap="Blues", colorbar=True)
ax.set_title("Matrice de Confusion - ComplementNB (Scikit-learn)", fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "confusion_matrix_sklearn_nb.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"  ✓ Sauvegardé : {OUTPUT_DIR / 'confusion_matrix_sklearn_nb.png'}")

# ==============================================================================
# 5. Figure 2 : Top N-grammes
# ==============================================================================
vectorizer = nb_pipeline.named_steps["tfidf"]
nb_model = nb_pipeline.named_steps["nb"]

feature_names = np.array(vectorizer.get_feature_names_out())
class_labels = nb_model.classes_
log_probs = nb_model.feature_log_prob_

n_top = 15
pos_idx = class_labels.tolist().index(1)
neg_idx = class_labels.tolist().index(0)

pos_features = feature_names[np.argsort(log_probs[pos_idx])][-n_top:]
neg_features = feature_names[np.argsort(log_probs[neg_idx])][-n_top:]

pos_scores = log_probs[pos_idx][np.argsort(log_probs[pos_idx])][-n_top:]
neg_scores = log_probs[neg_idx][np.argsort(log_probs[neg_idx])][-n_top:]

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Top features positives
axes[0].barh(pos_features, pos_scores, color='#2ca02c', alpha=0.8, edgecolor='black')
axes[0].set_xlabel('Log Probabilité', fontsize=11)
axes[0].set_title('Top 15 N-grammes Positifs', fontsize=12, fontweight='bold')
axes[0].grid(True, alpha=0.3)

# Top features négatives
axes[1].barh(neg_features, neg_scores, color='#d62728', alpha=0.8, edgecolor='black')
axes[1].set_xlabel('Log Probabilité', fontsize=11)
axes[1].set_title('Top 15 N-grammes Négatifs', fontsize=12, fontweight='bold')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "top_ngrams_features.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"  ✓ Sauvegardé : {OUTPUT_DIR / 'top_ngrams_features.png'}")

# ==============================================================================
# 6. Figure 3 : Métriques de performance
# ==============================================================================
fig, ax = plt.subplots(figsize=(10, 6))

metrics_names = ["Accuracy", "Precision", "Recall", "F1-Score"]
metrics_values = [acc, precision, recall, f1]
colors = ['#3498db', '#2ecc71', '#f39c12', '#e74c3c']

bars = ax.bar(metrics_names, metrics_values, color=colors, edgecolor='black', linewidth=1.5)

# Ajouter les valeurs sur les barres
for bar, val in zip(bars, metrics_values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
            f'{val:.4f}', ha='center', va='bottom', fontsize=12, fontweight='bold')

ax.set_ylabel("Score", fontsize=12)
ax.set_title("Performance du Modèle ComplementNB", fontsize=14, fontweight='bold')
ax.set_ylim(0, 1.1)
ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "sklearn_nb_metrics.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"  ✓ Sauvegardé : {OUTPUT_DIR / 'sklearn_nb_metrics.png'}")

# ==============================================================================
# Résumé
# ==============================================================================
print("\n" + "=" * 60)
print("Génération terminée avec succès!")
print("=" * 60)
print(f"\nFigures générées dans '{OUTPUT_DIR}':")
print("  1. confusion_matrix_sklearn_nb.png - Matrice de confusion")
print("  2. top_ngrams_features.png         - Top N-grammes pos/neg")
print("  3. sklearn_nb_metrics.png          - Métriques de performance")

print("\n=== Résultats ComplementNB ===")
print(f"Accuracy  : {acc:.4f} ({acc*100:.2f}%)")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1-Score  : {f1:.4f}")

print("\n=== Rapport de Classification ===")
print(classification_report(y_test, y_pred, target_names=["Négatif", "Positif"]))

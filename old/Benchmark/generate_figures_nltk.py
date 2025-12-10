"""
Script pour générer les figures du notebook naif_bays_nltk.ipynb
Compare NLTK NaiveBayesClassifier avec scikit-learn ComplementNB

Usage:
    python generate_figures_nltk.py

Output (dans outputs/):
    - confusion_matrix_nltk.png         : Matrice de confusion NLTK
    - nltk_vs_sklearn_comparison.png    : Comparaison métriques et temps
"""

import pandas as pd
import numpy as np
from pathlib import Path
import re
import random
import matplotlib.pyplot as plt
import seaborn as sns
import time
import os

# NLTK
import nltk
from nltk.classify import NaiveBayesClassifier
from nltk.classify.util import accuracy as nltk_accuracy

# Scikit-learn
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, classification_report)
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline

# Configuration
plt.style.use("seaborn-v0_8")
sns.set_palette("viridis")
DATA_DIR = Path("../data")
OUTPUT_DIR = Path("outputs")

# Créer le dossier de sortie
OUTPUT_DIR.mkdir(exist_ok=True)

# Télécharger les ressources NLTK
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)

print("=" * 60)
print("Génération des figures - NLTK vs Scikit-learn")
print("=" * 60)

# ==============================================================================
# 1. Chargement des données
# ==============================================================================
print("\n[1/6] Chargement des données...")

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
        labels.append("positive")

for file_path in (DATA_DIR / "Negative").glob("*.txt"):
    text = read_file_with_encoding(file_path)
    if text:
        texts.append(text)
        labels.append("negative")

raw_df = pd.DataFrame({"text": texts, "label": labels})
print(f"  ✓ Chargé {len(raw_df)} avis")

# ==============================================================================
# 2. Prétraitement
# ==============================================================================
print("\n[2/6] Prétraitement du texte arabe...")

arabic_diacritics = re.compile(r"[\u0617-\u061A\u064B-\u0652]")
stopwords_ar = {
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
    tokens = [tok for tok in text.split() if tok not in stopwords_ar]
    return " ".join(tokens)

raw_df["clean_text"] = raw_df["text"].apply(normalize_text)
print("  ✓ Prétraitement terminé")

# ==============================================================================
# 3. Extraction des features et entraînement NLTK
# ==============================================================================
print("\n[3/6] Entraînement du modèle NLTK...")

def extract_features_ngram(text: str, n_range=(1, 3)) -> dict:
    words = text.split()
    features = {}
    for n in range(n_range[0], n_range[1] + 1):
        for i in range(len(words) - n + 1):
            ngram = " ".join(words[i:i+n])
            features[ngram] = True
    return features

nltk_data = [(extract_features_ngram(row["clean_text"]), row["label"]) 
             for _, row in raw_df.iterrows()]

random.seed(42)
random.shuffle(nltk_data)

split_idx = int(len(nltk_data) * 0.7)
train_set = nltk_data[:split_idx]
test_set = nltk_data[split_idx:]

start_time = time.time()
classifier = NaiveBayesClassifier.train(train_set)
train_time_nltk = time.time() - start_time

y_true = [label for (features, label) in test_set]
y_pred_nltk = [classifier.classify(features) for (features, label) in test_set]

accuracy_nltk = accuracy_score(y_true, y_pred_nltk)
precision_nltk = precision_score(y_true, y_pred_nltk, pos_label="positive")
recall_nltk = recall_score(y_true, y_pred_nltk, pos_label="positive")
f1_nltk = f1_score(y_true, y_pred_nltk, pos_label="positive")

print(f"  ✓ NLTK - Accuracy: {accuracy_nltk:.4f}, F1: {f1_nltk:.4f}")

# ==============================================================================
# 4. Entraînement scikit-learn
# ==============================================================================
print("\n[4/6] Entraînement du modèle scikit-learn...")

X = raw_df["clean_text"].values
y = raw_df["label"].values

X_train, X_test, y_train_sk, y_test_sk = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

sklearn_pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 3), max_features=15000)),
    ("clf", ComplementNB(alpha=0.5))
])

start_time = time.time()
sklearn_pipeline.fit(X_train, y_train_sk)
train_time_sk = time.time() - start_time

y_pred_sk = sklearn_pipeline.predict(X_test)

accuracy_sk = accuracy_score(y_test_sk, y_pred_sk)
precision_sk = precision_score(y_test_sk, y_pred_sk, pos_label="positive")
recall_sk = recall_score(y_test_sk, y_pred_sk, pos_label="positive")
f1_sk = f1_score(y_test_sk, y_pred_sk, pos_label="positive")

print(f"  ✓ Scikit-learn - Accuracy: {accuracy_sk:.4f}, F1: {f1_sk:.4f}")

# ==============================================================================
# 5. Figure 1 : Matrice de confusion NLTK
# ==============================================================================
print("\n[5/6] Génération de la matrice de confusion NLTK...")

cm = confusion_matrix(y_true, y_pred_nltk, labels=["positive", "negative"])
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Positive", "Negative"],
            yticklabels=["Positive", "Negative"],
            annot_kws={"size": 14})
plt.title("Matrice de Confusion - NLTK Naive Bayes", fontsize=14, fontweight='bold')
plt.xlabel("Prédiction", fontsize=12)
plt.ylabel("Valeur Réelle", fontsize=12)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "confusion_matrix_nltk.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"  ✓ Sauvegardé : {OUTPUT_DIR / 'confusion_matrix_nltk.png'}")

# ==============================================================================
# 6. Figure 2 : Comparaison NLTK vs Scikit-learn
# ==============================================================================
print("\n[6/6] Génération du graphique comparatif...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Graphique des métriques
metrics = ["Accuracy", "Precision", "Recall", "F1-Score"]
x = np.arange(len(metrics))
width = 0.35

nltk_scores = [accuracy_nltk, precision_nltk, recall_nltk, f1_nltk]
sklearn_scores = [accuracy_sk, precision_sk, recall_sk, f1_sk]

bars1 = axes[0].bar(x - width/2, nltk_scores, width, label="NLTK", color="steelblue")
bars2 = axes[0].bar(x + width/2, sklearn_scores, width, label="Scikit-learn", color="darkorange")
axes[0].set_ylabel("Score", fontsize=11)
axes[0].set_title("Comparaison des Métriques : NLTK vs Scikit-learn", fontsize=12, fontweight='bold')
axes[0].set_xticks(x)
axes[0].set_xticklabels(metrics)
axes[0].legend()
axes[0].set_ylim(0.7, 1.0)
axes[0].grid(True, alpha=0.3)

# Ajouter les valeurs sur les barres
for i, (n, s) in enumerate(zip(nltk_scores, sklearn_scores)):
    axes[0].annotate(f"{n:.3f}", (i - width/2, n + 0.01), ha="center", fontsize=9)
    axes[0].annotate(f"{s:.3f}", (i + width/2, s + 0.01), ha="center", fontsize=9)

# Graphique du temps d'entraînement
times = [train_time_nltk, train_time_sk]
bars = axes[1].bar(["NLTK", "Scikit-learn"], times, color=["steelblue", "darkorange"], edgecolor='black')
axes[1].set_ylabel("Temps (secondes)", fontsize=11)
axes[1].set_title("Temps d'Entraînement", fontsize=12, fontweight='bold')
axes[1].grid(True, alpha=0.3)

for bar, t in zip(bars, times):
    axes[1].annotate(f"{t:.2f}s", (bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02),
                     ha="center", fontsize=11, fontweight='bold')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "nltk_vs_sklearn_comparison.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"  ✓ Sauvegardé : {OUTPUT_DIR / 'nltk_vs_sklearn_comparison.png'}")

# ==============================================================================
# Résumé
# ==============================================================================
print("\n" + "=" * 60)
print("Génération terminée avec succès!")
print("=" * 60)
print(f"\nFigures générées dans '{OUTPUT_DIR}':")
print("  1. confusion_matrix_nltk.png       - Matrice confusion NLTK")
print("  2. nltk_vs_sklearn_comparison.png  - Comparaison des métriques")

print("\n=== Résultats ===")
print(f"\n{'Métrique':<15} {'NLTK':<12} {'Scikit-learn':<12}")
print("-" * 40)
print(f"{'Accuracy':<15} {accuracy_nltk:<12.4f} {accuracy_sk:<12.4f}")
print(f"{'Precision':<15} {precision_nltk:<12.4f} {precision_sk:<12.4f}")
print(f"{'Recall':<15} {recall_nltk:<12.4f} {recall_sk:<12.4f}")
print(f"{'F1-Score':<15} {f1_nltk:<12.4f} {f1_sk:<12.4f}")
print(f"{'Temps (s)':<15} {train_time_nltk:<12.2f} {train_time_sk:<12.2f}")

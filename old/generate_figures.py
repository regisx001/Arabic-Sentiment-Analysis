"""
Script pour générer les figures du notebook Arabic Sentiment Analysis
Génère toutes les visualisations et les sauvegarde dans le dossier outputs/

Usage:
    python generate_figures.py

Output:
    - outputs/cv_comparison.png          : Comparaison F1 et métriques (validation croisée)
    - outputs/test_performance.png       : Performance sur le jeu de test
    - outputs/confusion_matrix_nb.png    : Matrice de confusion - Multinomial NB
    - outputs/confusion_matrix_ada.png   : Matrice de confusion - AdaBoost
    - outputs/label_distribution.png     : Distribution des classes
    - outputs/text_length_distribution.png : Distribution de la longueur des textes
"""

import pandas as pd
import numpy as np
from pathlib import Path
import re
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

# Configuration
plt.style.use("seaborn-v0_8")
sns.set_palette("viridis")
RANDOM_STATE = 42
DATA_DIR = Path("data")
OUTPUT_DIR = Path("outputs")

# Créer le dossier de sortie s'il n'existe pas
OUTPUT_DIR.mkdir(exist_ok=True)

print("=" * 60)
print("Génération des figures - Arabic Sentiment Analysis")
print("=" * 60)

# ==============================================================================
# 1. Chargement des données
# ==============================================================================
print("\n[1/7] Chargement des données...")

def read_file_with_encoding(file_path):
    """Lit un fichier avec gestion automatique de l'encodage."""
    encodings = ['utf-8', 'windows-1256', 'iso-8859-6', 'cp1256', 'latin-1']
    for encoding in encodings:
        try:
            with open(file_path, "r", encoding=encoding) as f:
                return f.read().strip()
        except UnicodeDecodeError:
            continue
    with open(file_path, "r", encoding='utf-8', errors='ignore') as f:
        return f.read().strip()

# Charger les données
texts, labels = [], []

positive_dir = DATA_DIR / "Positive"
for file_path in positive_dir.glob("*.txt"):
    text = read_file_with_encoding(file_path)
    if text:
        texts.append(text)
        labels.append(1)

negative_dir = DATA_DIR / "Negative"
for file_path in negative_dir.glob("*.txt"):
    text = read_file_with_encoding(file_path)
    if text:
        texts.append(text)
        labels.append(0)

df = pd.DataFrame({"text": texts, "label": labels})
print(f"  ✓ Chargé {len(df)} avis ({df['label'].sum()} positifs, {len(df) - df['label'].sum()} négatifs)")

# ==============================================================================
# 2. Prétraitement
# ==============================================================================
print("\n[2/7] Prétraitement du texte arabe...")

arabic_diacritics = re.compile(r"[\u0617-\u061A\u064B-\u0652]")
letter_map = {"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ؤ": "و", "ئ": "ي", "ة": "ه"}

stopwords = {
    # Stopwords de base
    "من", "إلى", "على", "عن", "في", "هذا", "هذه", "كان", "كانت",
    "هناك", "أنا", "هو", "هي", "الى", "ما", "لم", "لن", "كل", "قد",
    "مع", "أن", "إن", "لكن", "كما", "لأن", "او", "أي",
    # Stopwords enrichis
    "لا", "نعم", "بعد", "قبل", "عند", "حتى", "الذي", "التي", "اللذان", "اللتان",
    "الذين", "اللاتي", "اللواتي", "ذلك", "تلك", "هؤلاء", "أولئك", "أولاء",
    "بها", "به", "بهم", "بهن", "فيه", "فيها", "منها", "منه", "عليه", "عليها",
    "لها", "له", "لهم", "لهن", "بل", "لكن", "غير", "سوى", "إلا", "ليس",
    "ليست", "ليسوا", "لسن", "كانوا", "كن", "يكون", "تكون", "نكون",
    "هل", "كيف", "متى", "أين", "لماذا", "ماذا", "و", "ف", "ثم"
}

def normalize(text: str) -> str:
    """Normalise le texte arabe."""
    text = str(text).lower()
    text = arabic_diacritics.sub("", text)
    text = re.sub(r"ـ", "", text)  # tatweel
    for src, dst in letter_map.items():
        text = text.replace(src, dst)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\d+", " ", text)
    tokens = [tok for tok in text.split() if tok and tok not in stopwords]
    return " ".join(tokens)

df["clean_text"] = df["text"].apply(normalize)
print("  ✓ Prétraitement terminé")

# ==============================================================================
# 3. Figure 1 : Distribution des classes
# ==============================================================================
print("\n[3/7] Génération de la distribution des classes...")

fig, ax = plt.subplots(figsize=(8, 6))
label_counts = df['label'].value_counts()
colors = ['#d62728', '#2ca02c']  # Rouge pour négatif, Vert pour positif
bars = ax.bar(['Négatif', 'Positif'], [label_counts[0], label_counts[1]], color=colors, edgecolor='black')

# Ajouter les valeurs sur les barres
for bar, count in zip(bars, [label_counts[0], label_counts[1]]):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10, 
            f'{count}\n({count/len(df)*100:.1f}%)', 
            ha='center', va='bottom', fontsize=12, fontweight='bold')

ax.set_title('Distribution des Classes de Sentiments', fontsize=14, fontweight='bold')
ax.set_ylabel('Nombre d\'avis', fontsize=12)
ax.set_xlabel('Sentiment', fontsize=12)
ax.set_ylim(0, max(label_counts) * 1.15)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "label_distribution.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"  ✓ Sauvegardé : {OUTPUT_DIR / 'label_distribution.png'}")

# ==============================================================================
# 4. Figure 2 : Distribution de la longueur des textes
# ==============================================================================
print("\n[4/7] Génération de la distribution de longueur...")

df['text_length'] = df['clean_text'].apply(lambda x: len(x.split()))
df['char_length'] = df['clean_text'].apply(len)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Distribution par nombre de mots
for label, color, name in [(0, '#d62728', 'Négatif'), (1, '#2ca02c', 'Positif')]:
    subset = df[df['label'] == label]['text_length']
    axes[0].hist(subset, bins=30, alpha=0.6, color=color, label=f'{name} (moy: {subset.mean():.1f})')

axes[0].set_title('Distribution du Nombre de Mots par Sentiment', fontsize=12, fontweight='bold')
axes[0].set_xlabel('Nombre de mots', fontsize=11)
axes[0].set_ylabel('Fréquence', fontsize=11)
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Distribution par nombre de caractères
for label, color, name in [(0, '#d62728', 'Négatif'), (1, '#2ca02c', 'Positif')]:
    subset = df[df['label'] == label]['char_length']
    axes[1].hist(subset, bins=30, alpha=0.6, color=color, label=f'{name} (moy: {subset.mean():.1f})')

axes[1].set_title('Distribution du Nombre de Caractères par Sentiment', fontsize=12, fontweight='bold')
axes[1].set_xlabel('Nombre de caractères', fontsize=11)
axes[1].set_ylabel('Fréquence', fontsize=11)
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "text_length_distribution.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"  ✓ Sauvegardé : {OUTPUT_DIR / 'text_length_distribution.png'}")

# ==============================================================================
# 5. Entraînement des modèles et validation croisée
# ==============================================================================
print("\n[5/7] Entraînement des modèles (validation croisée 5-fold)...")

X = df["clean_text"].values
y = df["label"].values
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)

def make_hybrid_vectorizer():
    """Crée un vectoriseur hybride mots + caractères."""
    return FeatureUnion([
        ("word_ngrams", TfidfVectorizer(
            ngram_range=(1, 2), 
            max_features=10000,
            min_df=2,
            sublinear_tf=True
        )),
        ("char_ngrams", TfidfVectorizer(
            analyzer="char_wb", 
            ngram_range=(3, 5), 
            max_features=15000,
            min_df=2,
            sublinear_tf=True
        ))
    ])

pipelines = {
    "MultinomialNB": Pipeline([
        ("features", make_hybrid_vectorizer()),
        ("clf", MultinomialNB(alpha=0.3))
    ]),
    "AdaBoost": Pipeline([
        ("features", make_hybrid_vectorizer()),
        ("svd", TruncatedSVD(n_components=250, random_state=RANDOM_STATE)),
        ("scale", StandardScaler(with_mean=False)),
        ("clf", AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=2, random_state=RANDOM_STATE),
            n_estimators=150,
            learning_rate=0.5,
            random_state=RANDOM_STATE
        ))
    ])
}

scoring = {
    "f1": "f1_weighted",
    "accuracy": "accuracy",
    "precision": "precision_weighted",
    "recall": "recall_weighted"
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

cv_results = []
for name, pipe in pipelines.items():
    print(f"  Évaluation de {name}...")
    scores = cross_validate(pipe, df["clean_text"], df["label"], cv=cv, scoring=scoring, n_jobs=-1)
    summary = {metric: scores[f"test_{metric}"].mean() for metric in scoring}
    summary["model"] = name
    cv_results.append(summary)

cv_df = pd.DataFrame(cv_results).sort_values(by="f1", ascending=False)
print("  ✓ Validation croisée terminée")

# ==============================================================================
# 6. Figure 3 : Comparaison validation croisée
# ==============================================================================
print("\n[6/7] Génération des graphiques de validation croisée...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Comparaison F1
bars = sns.barplot(data=cv_df, x="model", y="f1", ax=axes[0], palette="viridis")
axes[0].set_title("Score F1 (Validation Croisée 5-fold)", fontsize=12, fontweight='bold')
axes[0].set_ylim(0.75, 0.95)
axes[0].set_ylabel("F1-Score")
axes[0].set_xlabel("Modèle")

# Ajouter les valeurs sur les barres
for i, (_, row) in enumerate(cv_df.iterrows()):
    axes[0].text(i, row['f1'] + 0.005, f"{row['f1']:.3f}", ha='center', fontsize=11, fontweight='bold')

# Comparaison toutes métriques
cv_melted = cv_df.melt(id_vars="model", value_vars=["f1", "accuracy", "precision", "recall"])
sns.barplot(data=cv_melted, x="variable", y="value", hue="model", ax=axes[1], palette="viridis")
axes[1].set_title("Comparaison des Métriques (CV 5-fold)", fontsize=12, fontweight='bold')
axes[1].set_ylim(0.75, 0.95)
axes[1].set_xlabel("Métrique")
axes[1].set_ylabel("Score")
axes[1].legend(title="Modèle", loc='lower right')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "cv_comparison.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"  ✓ Sauvegardé : {OUTPUT_DIR / 'cv_comparison.png'}")

# ==============================================================================
# 7. Entraînement des modèles optimisés
# ==============================================================================
print("\n[7/7] Entraînement des modèles optimisés et génération des matrices de confusion...")

# Multinomial NB optimisé
nb_optimized = Pipeline([
    ("features", FeatureUnion([
        ("word_ngrams", TfidfVectorizer(
            ngram_range=(1, 2), 
            max_features=8000,
            min_df=2,
            sublinear_tf=True
        )),
        ("char_ngrams", TfidfVectorizer(
            analyzer="char_wb", 
            ngram_range=(3, 4), 
            max_features=12000,
            min_df=2,
            sublinear_tf=True
        ))
    ])),
    ("clf", MultinomialNB(alpha=0.01))
])

# AdaBoost optimisé
ada_optimized = Pipeline([
    ("features", FeatureUnion([
        ("word_ngrams", TfidfVectorizer(
            ngram_range=(1, 2), 
            max_features=16000,
            min_df=2,
            sublinear_tf=True
        )),
        ("char_ngrams", TfidfVectorizer(
            analyzer="char_wb", 
            ngram_range=(3, 5), 
            max_features=20000,
            min_df=2,
            sublinear_tf=True
        ))
    ])),
    ("svd", TruncatedSVD(n_components=350, random_state=RANDOM_STATE)),
    ("scale", StandardScaler(with_mean=False)),
    ("clf", AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=3, random_state=RANDOM_STATE),
        n_estimators=250,
        learning_rate=1.0,
        random_state=RANDOM_STATE
    ))
])

print("  Entraînement de Multinomial NB...")
nb_optimized.fit(X_train, y_train)
print("  Entraînement d'AdaBoost...")
ada_optimized.fit(X_train, y_train)

best_models = {
    "MultinomialNB (optimisé)": nb_optimized,
    "AdaBoost (optimisé)": ada_optimized
}

# Évaluation
def evaluate(name, estimator):
    preds = estimator.predict(X_test)
    report = classification_report(y_test, preds, digits=4, output_dict=True)
    return {
        "model": name,
        "accuracy": report["accuracy"],
        "precision": report["weighted avg"]["precision"],
        "recall": report["weighted avg"]["recall"],
        "f1": report["weighted avg"]["f1-score"]
    }

final_results = []
for name, est in best_models.items():
    result = evaluate(name, est)
    final_results.append(result)
    print(f"  {name}: F1={result['f1']:.4f}, Acc={result['accuracy']:.4f}")

final_df = pd.DataFrame(final_results).sort_values(by="f1", ascending=False)

# Figure 4 : Performance sur le jeu de test
fig, ax = plt.subplots(figsize=(10, 5))
final_melted = final_df.melt(id_vars="model", value_vars=["f1", "accuracy", "precision", "recall"])
sns.barplot(data=final_melted, x="variable", y="value", hue="model", ax=ax, palette="viridis")
ax.set_title("Performance des Modèles Optimisés (Jeu de Test)", fontsize=12, fontweight='bold')
ax.set_ylim(0.75, 0.95)
ax.set_xlabel("Métrique")
ax.set_ylabel("Score")
ax.legend(title="Modèle", loc='lower right')
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "test_performance.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"  ✓ Sauvegardé : {OUTPUT_DIR / 'test_performance.png'}")

# Matrices de confusion
for name, est, filename in [
    ("MultinomialNB (optimisé)", nb_optimized, "confusion_matrix_nb.png"),
    ("AdaBoost (optimisé)", ada_optimized, "confusion_matrix_ada.png")
]:
    preds = est.predict(X_test)
    cm = confusion_matrix(y_test, preds)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    disp = ConfusionMatrixDisplay(cm, display_labels=["Négatif", "Positif"])
    disp.plot(cmap="Blues", ax=ax, colorbar=True)
    ax.set_title(f"Matrice de Confusion - {name}", fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Sauvegardé : {OUTPUT_DIR / filename}")

# ==============================================================================
# Résumé final
# ==============================================================================
print("\n" + "=" * 60)
print("Génération terminée avec succès!")
print("=" * 60)
print(f"\nFigures générées dans le dossier '{OUTPUT_DIR}':")
print("  1. label_distribution.png       - Distribution des classes")
print("  2. text_length_distribution.png - Distribution de longueur")
print("  3. cv_comparison.png            - Résultats validation croisée")
print("  4. test_performance.png         - Performance jeu de test")
print("  5. confusion_matrix_nb.png      - Matrice confusion NB")
print("  6. confusion_matrix_ada.png     - Matrice confusion AdaBoost")

print("\n=== Résultats finaux ===")
print(final_df.to_string(index=False))

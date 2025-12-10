"""
Script pour générer les figures du notebook "Scikit-learn vs MLxtend pour l'Analyse de Sentiments Arabe"
Benchmark comparatif entre les modèles scikit-learn et les ensembles MLxtend

Usage:
    python generate_figures_sklearn_vs_mlxtend.py

Output (dans outputs/):
    - benchmark_sklearn_vs_mlxtend.png      : Comparaison globale
    - confusion_matrix_best_models.png      : Matrices de confusion des meilleurs modèles
    - f1_scores_comparison.png              : Comparaison F1 par modèle
    - training_time_comparison.png          : Comparaison temps d'entraînement
"""

import pandas as pd
import numpy as np
from pathlib import Path
import re
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
warnings.filterwarnings('ignore')

# Scikit-learn
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             confusion_matrix, ConfusionMatrixDisplay, classification_report)
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler

# MLxtend
from mlxtend.classifier import EnsembleVoteClassifier, StackingClassifier

# Configuration
plt.style.use("seaborn-v0_8")
sns.set_palette("viridis")
DATA_DIR = Path("../data")
OUTPUT_DIR = Path("outputs")

# Créer le dossier de sortie
OUTPUT_DIR.mkdir(exist_ok=True)

print("=" * 70)
print("Génération des figures - Scikit-learn vs MLxtend")
print("=" * 70)

# ==============================================================================
# 1. Chargement des données
# ==============================================================================
print("\n[1/8] Chargement des données...")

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
print(f"  ✓ Chargé {len(raw_df)} avis")

# ==============================================================================
# 2. Prétraitement
# ==============================================================================
print("\n[2/8] Prétraitement du texte arabe...")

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
# 3. Préparation des données
# ==============================================================================
print("\n[3/8] Préparation des données...")

X = raw_df["clean_text"].values
y = raw_df["label"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)

# Vectorisation TF-IDF
tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=7000)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# Réduction SVD pour AdaBoost
svd = TruncatedSVD(n_components=200, random_state=42)
X_train_svd = svd.fit_transform(X_train_tfidf)
X_test_svd = svd.transform(X_test_tfidf)

scaler = StandardScaler(with_mean=False)
X_train_scaled = scaler.fit_transform(X_train_svd)
X_test_scaled = scaler.transform(X_test_svd)

print(f"  ✓ TF-IDF shape: {X_train_tfidf.shape}")

# ==============================================================================
# 4. Fonction d'évaluation
# ==============================================================================
def evaluate_model(name, model, X_train, X_test, y_train, y_test, library="sklearn"):
    start_time = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start_time
    
    preds = model.predict(X_test)
    
    acc = accuracy_score(y_test, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, preds, average="weighted", zero_division=0
    )
    
    return {
        "model": name,
        "library": library,
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "train_time": train_time,
        "predictions": preds
    }

all_results = []

# ==============================================================================
# 5. Modèles Scikit-learn
# ==============================================================================
print("\n[4/8] Entraînement des modèles scikit-learn...")

# CART
cart_model = DecisionTreeClassifier(max_depth=25, min_samples_leaf=5, random_state=42)
result = evaluate_model("CART", cart_model, X_train_tfidf, X_test_tfidf, y_train, y_test, "sklearn")
all_results.append(result)
print(f"  ✓ CART - F1: {result['f1']:.4f}")

# Multinomial NB
nb_model = MultinomialNB(alpha=0.5)
result = evaluate_model("Multinomial NB", nb_model, X_train_tfidf, X_test_tfidf, y_train, y_test, "sklearn")
all_results.append(result)
print(f"  ✓ Multinomial NB - F1: {result['f1']:.4f}")

# Logistic Regression
lr_model = LogisticRegression(max_iter=1000, random_state=42)
result = evaluate_model("Logistic Regression", lr_model, X_train_tfidf, X_test_tfidf, y_train, y_test, "sklearn")
all_results.append(result)
print(f"  ✓ Logistic Regression - F1: {result['f1']:.4f}")

# Random Forest
rf_model = RandomForestClassifier(n_estimators=100, max_depth=20, random_state=42, n_jobs=-1)
result = evaluate_model("Random Forest", rf_model, X_train_tfidf, X_test_tfidf, y_train, y_test, "sklearn")
all_results.append(result)
print(f"  ✓ Random Forest - F1: {result['f1']:.4f}")

# AdaBoost
ada_model = AdaBoostClassifier(
    estimator=DecisionTreeClassifier(max_depth=2),
    n_estimators=100, learning_rate=0.7, random_state=42
)
result = evaluate_model("AdaBoost", ada_model, X_train_scaled, X_test_scaled, y_train, y_test, "sklearn")
all_results.append(result)
print(f"  ✓ AdaBoost - F1: {result['f1']:.4f}")

# ==============================================================================
# 6. Modèles MLxtend
# ==============================================================================
print("\n[5/8] Entraînement des modèles MLxtend...")

# Hard Voting
clf1 = LogisticRegression(max_iter=1000, random_state=42)
clf2 = MultinomialNB(alpha=0.5)
clf3 = RandomForestClassifier(n_estimators=50, max_depth=15, random_state=42, n_jobs=-1)

hard_vote = EnsembleVoteClassifier(clfs=[clf1, clf2, clf3], voting='hard')
result = evaluate_model("Hard Voting", hard_vote, X_train_tfidf, X_test_tfidf, y_train, y_test, "mlxtend")
all_results.append(result)
print(f"  ✓ Hard Voting - F1: {result['f1']:.4f}")

# Soft Voting
clf1 = LogisticRegression(max_iter=1000, random_state=42)
clf2 = MultinomialNB(alpha=0.5)
clf3 = RandomForestClassifier(n_estimators=50, max_depth=15, random_state=42, n_jobs=-1)

soft_vote = EnsembleVoteClassifier(clfs=[clf1, clf2, clf3], weights=[1, 2, 1], voting='soft')
result = evaluate_model("Soft Voting", soft_vote, X_train_tfidf, X_test_tfidf, y_train, y_test, "mlxtend")
soft_vote_preds = result['predictions']
all_results.append(result)
print(f"  ✓ Soft Voting - F1: {result['f1']:.4f}")

# Stacking (LR meta)
clf1 = MultinomialNB(alpha=0.5)
clf2 = DecisionTreeClassifier(max_depth=15, random_state=42)
clf3 = LogisticRegression(max_iter=500, random_state=42)
meta_lr = LogisticRegression(max_iter=500, random_state=42)

stacking_lr = StackingClassifier(classifiers=[clf1, clf2, clf3], meta_classifier=meta_lr, use_probas=True)
result = evaluate_model("Stacking (LR)", stacking_lr, X_train_tfidf, X_test_tfidf, y_train, y_test, "mlxtend")
all_results.append(result)
print(f"  ✓ Stacking (LR) - F1: {result['f1']:.4f}")

# Stacking (RF meta)
clf1 = MultinomialNB(alpha=0.5)
clf2 = DecisionTreeClassifier(max_depth=15, random_state=42)
clf3 = LogisticRegression(max_iter=500, random_state=42)
meta_rf = RandomForestClassifier(n_estimators=50, max_depth=10, random_state=42)

stacking_rf = StackingClassifier(classifiers=[clf1, clf2, clf3], meta_classifier=meta_rf, use_probas=True)
result = evaluate_model("Stacking (RF)", stacking_rf, X_train_tfidf, X_test_tfidf, y_train, y_test, "mlxtend")
all_results.append(result)
print(f"  ✓ Stacking (RF) - F1: {result['f1']:.4f}")

# ==============================================================================
# 7. Génération des figures
# ==============================================================================
print("\n[6/8] Génération des figures...")

results_df = pd.DataFrame(all_results)

# Figure 1 : Benchmark complet
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

colors = ['#2ecc71' if lib == 'sklearn' else '#3498db' for lib in results_df['library']]

# F1-Score par modèle
ax1 = axes[0, 0]
bars1 = ax1.barh(results_df['model'], results_df['f1'], color=colors, edgecolor='black')
ax1.set_xlabel('F1-Score', fontsize=11)
ax1.set_title('F1-Score par Modèle', fontsize=12, fontweight='bold')
ax1.axvline(x=results_df['f1'].mean(), color='red', linestyle='--', label=f'Moyenne: {results_df["f1"].mean():.3f}')
ax1.legend()
ax1.set_xlim(0.7, 0.9)

# Accuracy par modèle
ax2 = axes[0, 1]
bars2 = ax2.barh(results_df['model'], results_df['accuracy'], color=colors, edgecolor='black')
ax2.set_xlabel('Accuracy', fontsize=11)
ax2.set_title('Accuracy par Modèle', fontsize=12, fontweight='bold')
ax2.axvline(x=results_df['accuracy'].mean(), color='red', linestyle='--', label=f'Moyenne: {results_df["accuracy"].mean():.3f}')
ax2.legend()
ax2.set_xlim(0.7, 0.9)

# Temps d'entraînement
ax3 = axes[1, 0]
bars3 = ax3.barh(results_df['model'], results_df['train_time'], color=colors, edgecolor='black')
ax3.set_xlabel('Temps (secondes)', fontsize=11)
ax3.set_title('Temps d\'Entraînement', fontsize=12, fontweight='bold')

# Moyenne sklearn vs MLxtend
ax4 = axes[1, 1]
sklearn_metrics = results_df[results_df['library'] == 'sklearn'][['accuracy', 'precision', 'recall', 'f1']].mean()
mlxtend_metrics = results_df[results_df['library'] == 'mlxtend'][['accuracy', 'precision', 'recall', 'f1']].mean()

x = np.arange(4)
width = 0.35
bars_sk = ax4.bar(x - width/2, sklearn_metrics.values, width, label='Scikit-learn', color='#2ecc71', edgecolor='black')
bars_ml = ax4.bar(x + width/2, mlxtend_metrics.values, width, label='MLxtend', color='#3498db', edgecolor='black')
ax4.set_ylabel('Score', fontsize=11)
ax4.set_title('Moyenne des Métriques : Scikit-learn vs MLxtend', fontsize=12, fontweight='bold')
ax4.set_xticks(x)
ax4.set_xticklabels(['Accuracy', 'Precision', 'Recall', 'F1'])
ax4.legend()
ax4.set_ylim(0.75, 0.9)

# Ajouter les valeurs
for i, (sk, ml) in enumerate(zip(sklearn_metrics.values, mlxtend_metrics.values)):
    ax4.annotate(f'{sk:.3f}', (i - width/2, sk + 0.005), ha='center', fontsize=9)
    ax4.annotate(f'{ml:.3f}', (i + width/2, ml + 0.005), ha='center', fontsize=9)

# Légende globale
fig.text(0.5, 0.02, '🟢 Scikit-learn    🔵 MLxtend', ha='center', fontsize=12)

plt.tight_layout(rect=[0, 0.05, 1, 1])
plt.savefig(OUTPUT_DIR / "benchmark_sklearn_vs_mlxtend.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"  ✓ Sauvegardé : {OUTPUT_DIR / 'benchmark_sklearn_vs_mlxtend.png'}")

# ==============================================================================
# Figure 2 : Matrices de confusion des meilleurs modèles
# ==============================================================================
print("\n[7/8] Génération des matrices de confusion...")

# Réentraîner les meilleurs modèles
nb_final = MultinomialNB(alpha=0.5)
nb_final.fit(X_train_tfidf, y_train)
nb_preds = nb_final.predict(X_test_tfidf)

clf1 = LogisticRegression(max_iter=1000, random_state=42)
clf2 = MultinomialNB(alpha=0.5)
clf3 = RandomForestClassifier(n_estimators=50, max_depth=15, random_state=42, n_jobs=-1)
soft_vote_final = EnsembleVoteClassifier(clfs=[clf1, clf2, clf3], weights=[1, 2, 1], voting='soft')
soft_vote_final.fit(X_train_tfidf, y_train)
soft_preds = soft_vote_final.predict(X_test_tfidf)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Sklearn - Multinomial NB
cm_nb = confusion_matrix(y_test, nb_preds)
disp1 = ConfusionMatrixDisplay(cm_nb, display_labels=["Négatif", "Positif"])
disp1.plot(ax=axes[0], cmap='Greens', colorbar=True)
axes[0].set_title('Scikit-learn: Multinomial NB', fontsize=12, fontweight='bold')

# MLxtend - Soft Voting
cm_soft = confusion_matrix(y_test, soft_preds)
disp2 = ConfusionMatrixDisplay(cm_soft, display_labels=["Négatif", "Positif"])
disp2.plot(ax=axes[1], cmap='Blues', colorbar=True)
axes[1].set_title('MLxtend: Soft Voting Ensemble', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "confusion_matrix_best_models.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"  ✓ Sauvegardé : {OUTPUT_DIR / 'confusion_matrix_best_models.png'}")

# ==============================================================================
# Figure 3 : F1-Score Comparison (graphique à barres verticales)
# ==============================================================================
fig, ax = plt.subplots(figsize=(12, 6))

x = np.arange(len(results_df))
bars = ax.bar(x, results_df['f1'], color=colors, edgecolor='black', linewidth=1.2)

ax.set_xlabel('Modèle', fontsize=12)
ax.set_ylabel('F1-Score', fontsize=12)
ax.set_title('Comparaison F1-Score : Tous les Modèles', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(results_df['model'], rotation=45, ha='right')
ax.set_ylim(0.7, 0.9)
ax.axhline(y=results_df['f1'].mean(), color='red', linestyle='--', label=f'Moyenne: {results_df["f1"].mean():.3f}')
ax.legend()
ax.grid(True, alpha=0.3, axis='y')

# Ajouter les valeurs
for i, (bar, val) in enumerate(zip(bars, results_df['f1'])):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
            f'{val:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "f1_scores_comparison.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"  ✓ Sauvegardé : {OUTPUT_DIR / 'f1_scores_comparison.png'}")

# ==============================================================================
# Figure 4 : Training Time Comparison
# ==============================================================================
fig, ax = plt.subplots(figsize=(10, 6))

bars = ax.bar(results_df['model'], results_df['train_time'], color=colors, edgecolor='black')
ax.set_xlabel('Modèle', fontsize=12)
ax.set_ylabel('Temps (secondes)', fontsize=12)
ax.set_title('Temps d\'Entraînement par Modèle', fontsize=14, fontweight='bold')
plt.xticks(rotation=45, ha='right')
ax.grid(True, alpha=0.3, axis='y')

# Ajouter les valeurs
for bar, val in zip(bars, results_df['train_time']):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
            f'{val:.2f}s', ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "training_time_comparison.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"  ✓ Sauvegardé : {OUTPUT_DIR / 'training_time_comparison.png'}")

# ==============================================================================
# Résumé
# ==============================================================================
print("\n" + "=" * 70)
print("Génération terminée avec succès!")
print("=" * 70)
print(f"\nFigures générées dans '{OUTPUT_DIR}':")
print("  1. benchmark_sklearn_vs_mlxtend.png   - Benchmark complet")
print("  2. confusion_matrix_best_models.png   - Matrices de confusion")
print("  3. f1_scores_comparison.png           - Comparaison F1")
print("  4. training_time_comparison.png       - Temps d'entraînement")

print("\n=== TABLEAU RÉCAPITULATIF ===")
results_display = results_df[['model', 'library', 'accuracy', 'f1', 'train_time']].copy()
results_display = results_display.sort_values('f1', ascending=False)
results_display['accuracy'] = results_display['accuracy'].apply(lambda x: f'{x:.4f}')
results_display['f1'] = results_display['f1'].apply(lambda x: f'{x:.4f}')
results_display['train_time'] = results_display['train_time'].apply(lambda x: f'{x:.3f}s')
print(results_display.to_string(index=False))

print("\n=== MEILLEURS MODÈLES ===")
best_sklearn = results_df[results_df['library'] == 'sklearn'].nlargest(1, 'f1').iloc[0]
best_mlxtend = results_df[results_df['library'] == 'mlxtend'].nlargest(1, 'f1').iloc[0]

print(f"\n🥇 Meilleur Scikit-learn : {best_sklearn['model']}")
print(f"   F1-Score: {best_sklearn['f1']:.4f}, Accuracy: {best_sklearn['accuracy']:.4f}")

print(f"\n🥇 Meilleur MLxtend : {best_mlxtend['model']}")
print(f"   F1-Score: {best_mlxtend['f1']:.4f}, Accuracy: {best_mlxtend['accuracy']:.4f}")

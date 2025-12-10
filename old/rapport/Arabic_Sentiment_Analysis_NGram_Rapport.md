# Rapport Académique : Analyse de Sentiments Arabe avec N-Grammes et Apprentissage Automatique

---

## Page de Titre

**Titre du Projet :** Implémentation d'Algorithmes d'Apprentissage Automatique pour l'Analyse de Sentiments en Arabe avec des Caractéristiques N-Grammes

**Auteurs :** EL GHARIB Mahmoud
              EL ATTARI Taki eddine
              ZARQI Ezzoubir

**Institution :** Faculté des Sciences et Techniques de Tanger - Université
Abdelmalek Essaâdi - Departement Informatique

**Programme :** MST : Intelligence Artificielle et Sciences de Données
**Encadrant(s) :** PR. M’hamed AIT KBIR
**Date :** 04 Décembre 2025

---

## Table des Matières

1. [Résumé (Abstract)](#1-résumé-abstract)
2. [Introduction](#2-introduction)
   - 2.1 Contexte et Motivation
   - 2.2 Définition du Problème
   - 2.3 Importance de l'Analyse de Sentiments en Arabe
   - 2.4 Objectifs du Projet
   - 2.5 Organisation du Rapport
3. [Revue de la Littérature](#3-revue-de-la-littérature)
   - 3.1 Analyse de Sentiments : Fondements
   - 3.2 Défis Spécifiques à la Langue Arabe
   - 3.3 Approches N-Grammes en NLP
   - 3.4 Algorithmes de Classification : NB vs AdaBoost
   - 3.5 Travaux Connexes
4. [Description des Données](#4-description-des-données)
   - 4.1 Sources des Données
   - 4.2 Statistiques du Dataset
   - 4.3 Analyse Exploratoire
5. [Méthodologie](#5-méthodologie)
   - 5.1 Pipeline de Prétraitement Arabe
   - 5.2 Extraction des Caractéristiques (N-Grammes)
   - 5.3 Modèles Implémentés
   - 5.4 Métriques d'Évaluation
6. [Implémentation et Expérimentations](#6-implémentation-et-expérimentations)
   - 6.1 Notebook Principal : arabic_sentiment_advanced.ipynb
   - 6.2 Benchmarks Comparatifs
7. [Résultats et Analyse](#7-résultats-et-analyse)
   - 7.1 Performance du Notebook Principal
   - 7.2 Benchmark NLTK vs Scikit-learn
   - 7.3 Benchmark Scikit-learn vs MLxtend
   - 7.4 Analyse des Erreurs
8. [Discussion](#8-discussion)
   - 8.1 Interprétation des Résultats
   - 8.2 Défis Linguistiques Rencontrés
   - 8.3 Comparaison avec la Littérature
   - 8.4 Limitations
9. [Conclusion et Perspectives](#9-conclusion-et-perspectives)
10. [Références Bibliographiques](#10-références-bibliographiques)
11. [Annexes](#11-annexes)

---

## 1. Résumé (Abstract)

Ce projet porte sur l'analyse de sentiments pour des textes en langue arabe, avec pour objectif de classifier automatiquement des tweets et avis en sentiments positifs ou négatifs. Nous implémentons et comparons plusieurs algorithmes d'apprentissage automatique — Naïve Bayes (Multinomial et Complement), AdaBoost, et des méthodes d'ensemble (Voting, Stacking) — en utilisant des caractéristiques N-grammes (mots et caractères) extraites via TF-IDF.

Notre pipeline intègre un prétraitement spécifique à l'arabe incluant la suppression des diacritiques (tashkeel), la normalisation des variantes orthographiques (أ/إ/آ→ا, ة→ه), et le filtrage de stopwords enrichis. Les expérimentations sont menées sur un corpus Twitter arabe de 2000 documents annotés (1000 positifs, 1000 négatifs).

Les résultats démontrent que le modèle **Multinomial Naïve Bayes optimisé** avec des N-grammes hybrides (mots + caractères) atteint une performance de **F1-Score = 89.5%**, surpassant AdaBoost (86.0%) et les modèles de base. La comparaison entre NLTK et scikit-learn montre des performances similaires (~86-87% F1) avec un avantage de vitesse pour scikit-learn (7× plus rapide). Les méthodes d'ensemble MLxtend (Soft Voting) égalent ou dépassent légèrement les modèles individuels.

**Mots-clés :** Analyse de sentiments, Arabe, N-grammes, Naïve Bayes, AdaBoost, TF-IDF, NLP, Apprentissage automatique

---

## 2. Introduction

### 2.1 Contexte et Motivation

L'essor des réseaux sociaux et des plateformes numériques a généré une quantité massive de données textuelles exprimant des opinions, des émotions et des attitudes. L'analyse de sentiments (ou opinion mining) est devenue un domaine crucial du Traitement Automatique du Langage Naturel (TALN/NLP), permettant d'extraire automatiquement la polarité émotionnelle des textes.

La langue arabe, parlée par plus de 400 millions de personnes et utilisée massivement sur les médias sociaux du Moyen-Orient et d'Afrique du Nord, présente des défis uniques pour le NLP :

- **Richesse morphologique** : système de racines trilitères, dérivation complexe
- **Variabilité orthographique** : diacritiques optionnels, formes multiples de lettres
- **Diversité dialectale** : MSA (Modern Standard Arabic) vs dialectes régionaux
- **Ressources limitées** : moins d'outils et de corpus annotés que pour l'anglais

### 2.2 Définition du Problème

**Problématique :** Comment classifier automatiquement et avec précision des textes courts en arabe (tweets, avis) en sentiments positifs ou négatifs, en tenant compte des spécificités linguistiques de l'arabe ?

**Formulation mathématique :** Étant donné un texte $d$ en arabe, prédire sa classe de sentiment $y \in \{positif, négatif\}$ :

$$\hat{y} = \arg\max_{c \in \{pos, neg\}} P(c | d)$$

### 2.3 Importance de l'Analyse de Sentiments en Arabe

L'analyse de sentiments en arabe répond à des besoins concrets :

| Domaine | Application |
|---------|-------------|
| **Marketing** | Analyse de la réputation de marque, feedback client |
| **Politique** | Veille d'opinion publique, prédiction électorale |
| **Finance** | Analyse de sentiment de marché, trading algorithmique |
| **Santé publique** | Détection de tendances épidémiologiques via réseaux sociaux |
| **Modération** | Filtrage de contenus haineux ou toxiques |

### 2.4 Objectifs du Projet

1. **Construire un pipeline de prétraitement** adapté aux spécificités de l'arabe
2. **Implémenter et comparer** plusieurs algorithmes de classification (NB, AdaBoost, ensembles)
3. **Évaluer l'impact des N-grammes** (mots vs caractères, ordres différents)
4. **Réaliser des benchmarks** entre bibliothèques (NLTK vs scikit-learn vs MLxtend)
5. **Documenter les résultats** et proposer des recommandations

### 2.5 Organisation du Rapport

Ce rapport est structuré comme suit :
- **Section 3** : Revue de la littérature sur l'analyse de sentiments et le NLP arabe
- **Section 4** : Description détaillée des données utilisées
- **Section 5** : Méthodologie (prétraitement, features, modèles)
- **Section 6** : Détails d'implémentation et notebooks
- **Section 7** : Résultats expérimentaux et analyses
- **Section 8** : Discussion et interprétation
- **Section 9** : Conclusion et travaux futurs

---

## 3. Revue de la Littérature

### 3.1 Analyse de Sentiments : Fondements

L'analyse de sentiments vise à déterminer l'attitude, l'opinion ou l'émotion exprimée dans un texte. Trois approches principales existent :

1. **Approche basée sur les lexiques** : Utilisation de dictionnaires de mots avec polarité associée
2. **Approche par apprentissage supervisé** : Classification avec modèles ML entraînés sur données annotées
3. **Approche par apprentissage profond** : Réseaux de neurones (CNN, LSTM, Transformers)

Notre projet adopte l'**approche par apprentissage supervisé** avec des caractéristiques N-grammes.

### 3.2 Défis Spécifiques à la Langue Arabe

#### 3.2.1 Orthographe et Unicode

L'arabe présente des variations orthographiques significatives :

| Phénomène | Exemple | Normalisation |
|-----------|---------|---------------|
| Variantes de Alef | أ, إ, آ | → ا |
| Ta Marbuta vs Ha | ة | → ه |
| Alef Maqsura | ى | → ي |
| Hamza sur support | ؤ, ئ | → و, ي |
| Diacritiques (Tashkeel) | كَتَبَ | → كتب |
| Tatweel (Kashida) | كتـــاب | → كتاب |

#### 3.2.2 Morphologie

L'arabe utilise un système de **racines et patterns** :
- Racine trilitère : ك-ت-ب (écrire)
- Dérivations : كتاب (livre), كاتب (écrivain), مكتبة (bibliothèque), كتابة (écriture)

Cette richesse morphologique augmente la variabilité du vocabulaire.

#### 3.2.3 Dialectes

| Type | Caractéristiques | Exemple |
|------|------------------|---------|
| MSA (Arabe Standard Moderne) | Formel, médias, littérature | الكتاب جميل |
| Dialecte Égyptien | Influence copte | الكتاب حلو أوي |
| Dialecte Levantin | Syrie, Liban, Jordanie | الكتاب كتير حلو |
| Dialecte Maghrébin | Afrique du Nord | الكتاب زوين بزاف |

### 3.3 Approches N-Grammes en NLP

Les N-grammes sont des séquences contiguës de N éléments :

- **Unigrammes (n=1)** : mots individuels → {رائع, جميل, سيء}
- **Bigrammes (n=2)** : paires de mots → {لن أعود, جدا رائع}
- **Trigrammes (n=3)** : triplets → {لن أعود مرة}
- **N-grammes de caractères** : séquences de caractères → {را, ائ, ئع}

**Avantages des N-grammes de caractères pour l'arabe :**
- Robustesse aux fautes d'orthographe
- Capture des patterns morphologiques
- Gestion des mots hors-vocabulaire (OOV)

### 3.4 Algorithmes de Classification : NB vs AdaBoost

#### 3.4.1 Naïve Bayes

**Théorème de Bayes :**
$$P(c|d) = \frac{P(d|c) \cdot P(c)}{P(d)}$$

**Hypothèse naïve d'indépendance :**
$$P(d|c) = \prod_{i=1}^{n} P(w_i|c)$$

**Variantes :**
- **MultinomialNB** : adapté aux comptages de mots (TF-IDF)
- **ComplementNB** : utilise le complément des classes, meilleur pour données déséquilibrées

#### 3.4.2 AdaBoost

AdaBoost (Adaptive Boosting) combine plusieurs classifieurs faibles :

$$H(x) = \text{sign}\left(\sum_{t=1}^{T} \alpha_t h_t(x)\right)$$

où $h_t$ sont des classifieurs faibles (arbres de décision peu profonds) et $\alpha_t$ leurs poids.

**Caractéristiques :**
- Focus sur les exemples mal classifiés
- Nécessite des features denses (réduction SVD recommandée)
- Sensible au bruit

### 3.5 Travaux Connexes

| Auteur(s) | Année | Approche | Dataset | Performance |
|-----------|-------|----------|---------|-------------|
| Abdulla et al. | 2013 | Corpus + Lexicon | Twitter arabe | ~80% Acc |
| Duwairi et al. | 2014 | SVM + N-grammes | Tweets arabes | ~85% F1 |
| Al-Moslmi et al. | 2017 | Survey complet | Multiple | Variable |
| Antoun et al. | 2020 | AraBERT (Transformer) | Multiple | ~90%+ F1 |

Notre projet s'inscrit dans la continuité de ces travaux en proposant une comparaison systématique de plusieurs algorithmes et bibliothèques.

---

## 4. Description des Données

### 4.1 Sources des Données

#### 4.1.1 Dataset Principal : Twitter Arabic Sentiment

**Source :** Dataset créé par Abdulla et Mahyoub (2013), disponible dans le dossier `data/`

**Collecte :**
- Crawler Twitter pour collecter des tweets en arabe
- Annotation manuelle par deux experts natifs
- Tie-breaker par un troisième annotateur en cas de désaccord

**Contenu :**
- Topics variés : politique, arts, actualités
- Mélange de MSA et dialecte jordanien
- Fichiers texte individuels dans `data/Positive/` et `data/Negative/`

#### 4.1.2 Article de Référence

Le fichier `Paper/Implementation of Machine Learning Algorithms in Arabic Sentiment Analysis Using N-Gram Features.pdf` fournit le cadre théorique et méthodologique de ce projet.

### 4.2 Statistiques du Dataset

```
┌─────────────────────────────────────────────────────────────┐
│                   STATISTIQUES DU DATASET                   │
├─────────────────────────────────────────────────────────────┤
│  Nombre total d'avis         │  2000                        │
│  Avis positifs               │  1000 (50%)                  │
│  Avis négatifs               │  1000 (50%)                  │
├─────────────────────────────────────────────────────────────┤
│  Mots moyens (positifs)      │  7.19                        │
│  Mots moyens (négatifs)      │  9.97                        │
│  Caractères moyens (positifs)│  40.04                       │
│  Caractères moyens (négatifs)│  59.02                       │
├─────────────────────────────────────────────────────────────┤
│  Distribution                │  Équilibrée (50/50)          │
│  Langue                      │  MSA + Dialecte jordanien    │
└─────────────────────────────────────────────────────────────┘
```

### 4.3 Analyse Exploratoire

#### Distribution des Labels

![Distribution des classes](../outputs/label_distribution.png)
*Figure 1 : Distribution équilibrée des classes positive/négative*

#### Distribution de la Longueur des Textes

![Distribution de longueur](../outputs/text_length_distribution.png)
*Figure 2 : Les avis négatifs tendent à être plus longs que les positifs*

#### Exemples de Données

| Texte Original | Texte Nettoyé | Label |
|----------------|---------------|-------|
| هَذَا الفِيلمُ رائِعٌ جِدّاً وأَنصَحُ الجَميعَ بِمُشاهَدَتِهِ! | الفيلم رايع جدا وانصح الجميع بمشاهدته | Positif |
| خدمة سيئة جدا ولن أعود مرة أخرى للأسف | خدمه سييه جدا لن اعود مره اخري للاسف | Négatif |

---

## 5. Méthodologie

### 5.1 Pipeline de Prétraitement Arabe

Le prétraitement est crucial pour le NLP arabe. Notre pipeline comprend 6 étapes :

```
Texte Brut → [1] Minuscules → [2] Diacritiques → [3] Tatweel → 
[4] Normalisation → [5] Nettoyage → [6] Stopwords → Texte Propre
```

#### Étape 1 : Conversion en Minuscules
```python
text = str(text).lower()
```

#### Étape 2 : Suppression des Diacritiques (Tashkeel)
```python
arabic_diacritics = re.compile(r"[\u0617-\u061A\u064B-\u0652]")
text = arabic_diacritics.sub("", text)
```

Les diacritiques Unicode supprimés :
- `\u064B-\u0652` : Fatha, Damma, Kasra, Shadda, Sukun, Tanwin

#### Étape 3 : Suppression du Tatweel
```python
text = re.sub(r"ـ", "", text)  # Caractère kashida/tatweel
```

#### Étape 4 : Normalisation des Lettres
```python
arabic_letter_map = {
    "أ": "ا", "إ": "ا", "آ": "ا",  # Variantes de Alef
    "ى": "ي",                      # Alef Maqsura
    "ؤ": "و", "ئ": "ي",            # Hamza sur support
    "ة": "ه"                       # Ta Marbuta
}
for src, dst in arabic_letter_map.items():
    text = text.replace(src, dst)
```

#### Étape 5 : Nettoyage (URLs, Ponctuation, Chiffres)
```python
text = re.sub(r"https?://\S+", " ", text)  # URLs
text = re.sub(r"[^\w\s]", " ", text)       # Ponctuation
text = re.sub(r"\d+", " ", text)           # Chiffres
```

#### Étape 6 : Filtrage des Stopwords

**Liste de base (27 mots) :**
```python
stopwords_base = {
    "من", "إلى", "على", "عن", "في", "هذا", "هذه", "كان", "كانت",
    "هناك", "أنا", "هو", "هي", "الى", "ما", "لم", "لن", "كل", "قد",
    "مع", "أن", "إن", "لكن", "كما", "لأن", "او", "أي"
}
```

**Liste enrichie (70+ mots) pour le notebook avancé :**
```python
stopwords_enriched = stopwords_base | {
    "لا", "نعم", "بعد", "قبل", "عند", "حتى", 
    "الذي", "التي", "اللذان", "اللتان", "الذين", "اللاتي",
    "ذلك", "تلك", "هؤلاء", "أولئك",
    "بها", "به", "بهم", "فيه", "فيها", "منها", "منه",
    "لها", "له", "لهم", "بل", "غير", "سوى", "إلا",
    "ليس", "ليست", "كانوا", "يكون", "تكون",
    "هل", "كيف", "متى", "أين", "لماذا", "ماذا", "و", "ف", "ثم"
}
```

#### Code Complet de Normalisation

```python
def normalize_text(text: str) -> str:
    """Normalise le texte arabe pour le traitement NLP."""
    # 1. Minuscules
    text = str(text).lower()
    
    # 2. Suppression des diacritiques
    arabic_diacritics = re.compile(r"[\u0617-\u061A\u064B-\u0652]")
    text = arabic_diacritics.sub("", text)
    
    # 3. Suppression du tatweel
    text = re.sub(r"ـ", "", text)
    
    # 4. Normalisation des lettres
    letter_map = {"أ":"ا", "إ":"ا", "آ":"ا", "ى":"ي", "ؤ":"و", "ئ":"ي", "ة":"ه"}
    for src, dst in letter_map.items():
        text = text.replace(src, dst)
    
    # 5. Nettoyage
    text = re.sub(r"https?://\S+", " ", text)  # URLs
    text = re.sub(r"[^\w\s]", " ", text)       # Ponctuation
    text = re.sub(r"\d+", " ", text)           # Chiffres
    
    # 6. Filtrage stopwords
    tokens = [tok for tok in text.split() if tok not in stopwords]
    return " ".join(tokens)
```

### 5.2 Extraction des Caractéristiques (N-Grammes)

#### 5.2.1 Vectorisation TF-IDF

**TF-IDF (Term Frequency - Inverse Document Frequency) :**

$$\text{TF-IDF}(t,d) = \text{TF}(t,d) \times \text{IDF}(t)$$

où :
- $\text{TF}(t,d)$ = fréquence du terme $t$ dans le document $d$
- $\text{IDF}(t) = \log\frac{N}{df(t)}$ avec $N$ = nombre total de documents

#### 5.2.2 Configuration des N-Grammes

| Type | ngram_range | max_features | Utilisation |
|------|-------------|--------------|-------------|
| Mots (baseline) | (1, 2) | 7000 | Benchmarks |
| Mots (avancé) | (1, 2) | 8000-16000 | Notebook principal |
| Caractères | (3, 5) | 12000-20000 | Notebook avancé |
| Hybride | mots + chars | 25000+ | Meilleure performance |

#### 5.2.3 Vectoriseur Hybride (FeatureUnion)

```python
from sklearn.pipeline import FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer

hybrid_vectorizer = FeatureUnion([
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
```

### 5.3 Modèles Implémentés

#### 5.3.1 Naïve Bayes

**MultinomialNB :**
```python
from sklearn.naive_bayes import MultinomialNB
nb_model = MultinomialNB(alpha=0.5)  # Lissage de Laplace
```

**ComplementNB (meilleur pour texte) :**
```python
from sklearn.naive_bayes import ComplementNB
cnb_model = ComplementNB(alpha=0.5)
```

#### 5.3.2 AdaBoost avec Réduction Dimensionnelle

```python
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler

ada_pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=7000)),
    ("svd", TruncatedSVD(n_components=200, random_state=42)),
    ("scale", StandardScaler(with_mean=False)),
    ("ada", AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=2),
        n_estimators=100,
        learning_rate=0.7,
        random_state=42
    ))
])
```

#### 5.3.3 Méthodes d'Ensemble (MLxtend)

**Voting Classifier :**
```python
from mlxtend.classifier import EnsembleVoteClassifier

soft_vote = EnsembleVoteClassifier(
    clfs=[clf1, clf2, clf3],
    weights=[1, 2, 1],  # NB avec poids supérieur
    voting='soft'
)
```

**Stacking Classifier :**
```python
from mlxtend.classifier import StackingClassifier

stacking = StackingClassifier(
    classifiers=[clf1, clf2, clf3],
    meta_classifier=LogisticRegression(),
    use_probas=True
)
```

### 5.4 Métriques d'Évaluation

| Métrique | Formule | Interprétation |
|----------|---------|----------------|
| **Accuracy** | $\frac{TP+TN}{TP+TN+FP+FN}$ | Proportion de prédictions correctes |
| **Precision** | $\frac{TP}{TP+FP}$ | Parmi les prédits positifs, combien sont vrais |
| **Recall** | $\frac{TP}{TP+FN}$ | Parmi les vrais positifs, combien sont détectés |
| **F1-Score** | $2 \times \frac{P \times R}{P + R}$ | Moyenne harmonique de Precision et Recall |

**Validation croisée stratifiée (5-fold) :**
```python
from sklearn.model_selection import StratifiedKFold, cross_validate

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_validate(model, X, y, cv=cv, scoring=['f1_weighted', 'accuracy'])
```

---

## 6. Implémentation et Expérimentations

### 6.1 Notebook Principal : arabic_sentiment_advanced.ipynb

#### Structure du Notebook

```
arabic_sentiment_advanced.ipynb
│
├── 1. Chargement et préparation des données
│   ├── Gestion des encodages (UTF-8, Windows-1256, etc.)
│   └── Prétraitement avec stopwords enrichis (70+ mots)
│
├── 2. Pipelines avancés avec N-grammes hybrides
│   ├── FeatureUnion : mots (1-2) + caractères (3-5)
│   └── Validation croisée stratifiée 5-fold
│
├── 3. Construction des modèles optimisés
│   ├── MultinomialNB (alpha=0.01)
│   └── AdaBoost (250 estimateurs, profondeur=3)
│
├── 4. Évaluation finale sur le jeu de test
│   ├── Rapports de classification détaillés
│   └── Matrices de confusion
│
└── 5. Résultats et conclusions
```

#### Améliorations Clés

| Amélioration | Description | Impact |
|--------------|-------------|--------|
| Stopwords enrichis | 70+ mots vides arabes | Meilleur filtrage |
| N-grammes hybrides | Mots + caractères | +5-7% F1 |
| GridSearchCV | Optimisation automatique | Hyperparamètres optimaux |
| Validation croisée | 5-fold stratifié | Évaluation robuste |
| Sublinear TF | $1 + \log(tf)$ | Atténue les termes fréquents |

### 6.2 Benchmarks Comparatifs

#### 6.2.1 Benchmark : NLTK vs Scikit-learn

**Fichier :** `Benchmark/naif_bays_nltk.ipynb`

**Objectif :** Comparer le NaiveBayesClassifier de NLTK avec ComplementNB de scikit-learn

**Différences d'approche :**

| Aspect | NLTK | Scikit-learn |
|--------|------|--------------|
| **Représentation** | Dict `{mot: True}` | Vecteurs TF-IDF |
| **Pondération** | Binaire (présence/absence) | Continue [0, 1] |
| **API** | `classifier.train()` | `pipeline.fit()` |
| **Interprétabilité** | `show_most_informative_features()` | `feature_log_prob_` |
| **Performance** | Légèrement supérieure | ~7× plus rapide |

**Code NLTK :**
```python
import nltk
from nltk.classify import NaiveBayesClassifier

def extract_features_ngram(text, n_range=(1, 3)):
    words = text.split()
    features = {}
    for n in range(n_range[0], n_range[1] + 1):
        for i in range(len(words) - n + 1):
            ngram = " ".join(words[i:i+n])
            features[ngram] = True
    return features

nltk_data = [(extract_features_ngram(text), label) for text, label in data]
classifier = NaiveBayesClassifier.train(train_data)
```

#### 6.2.2 Benchmark : Scikit-learn vs MLxtend

**Fichier :** `Benchmark/Scikit-learn vs MLxtend pour l'Analyse de Sentiments Arabe.ipynb`

**Modèles comparés :**

*Scikit-learn :*
- CART (Decision Tree)
- Multinomial Naive Bayes
- Logistic Regression
- Random Forest
- AdaBoost

*MLxtend :*
- EnsembleVoteClassifier (Hard Voting)
- EnsembleVoteClassifier (Soft Voting avec poids)
- StackingClassifier (méta: Logistic Regression)
- StackingClassifier (méta: Random Forest)

---

## 7. Résultats et Analyse

### 7.1 Performance du Notebook Principal (arabic_sentiment_advanced.ipynb)

#### Résultats de la Validation Croisée (5-fold)

| Modèle | F1-Score | Accuracy | Precision | Recall |
|--------|----------|----------|-----------|--------|
| **MultinomialNB (hybride)** | **0.895** | **0.895** | **0.895** | **0.895** |
| AdaBoost (hybride) | 0.860 | 0.860 | 0.862 | 0.860 |

#### Résultats sur le Jeu de Test

```
============================================================
MultinomialNB (optimisé) - Rapport de classification détaillé
============================================================
              precision    recall  f1-score   support

    Négatif     0.8964    0.8950    0.8957       200
    Positif     0.8936    0.8950    0.8943       200

   accuracy                         0.8950       400
  macro avg     0.8950    0.8950    0.8950       400
weighted avg    0.8950    0.8950    0.8950       400
```

![Matrice de confusion - MultinomialNB](../outputs/confusion_matrix_nb.png)
*Figure 3 : Matrice de confusion du modèle Multinomial NB optimisé*

#### Comparaison Validation Croisée

![Comparaison CV](../outputs/cv_comparison.png)
*Figure 4 : Comparaison F1 et métriques en validation croisée 5-fold*

#### Performance sur le Jeu de Test

![Performance Test](../outputs/test_performance.png)
*Figure 5 : Performance des modèles optimisés sur le jeu de test*

#### Matrice de Confusion - AdaBoost

![Matrice de confusion - AdaBoost](../outputs/confusion_matrix_ada.png)
*Figure 6 : Matrice de confusion du modèle AdaBoost optimisé*

### 7.2 Benchmark NLTK vs Scikit-learn

#### Tableau Comparatif Détaillé

```
┌─────────────────────┬──────────────────────┬───────────────────────┐
│ MÉTRIQUE            │ NLTK                 │ SCIKIT-LEARN          │
│                     │ NaiveBayesClassifier │ ComplementNB          │
├─────────────────────┼──────────────────────┼───────────────────────┤
│ Accuracy            │ 86.64%               │ 85.98%                │
│ Precision (global)  │ 82.88%               │ 86.14%                │
│ Recall (global)     │ 92.31%               │ 85.98%                │
│ F1-Score (global)   │ 87.34%               │ 85.96%                │
├─────────────────────┼──────────────────────┼───────────────────────┤
│ Temps entraînement  │ ~0.36 secondes       │ ~0.05 secondes        │
└─────────────────────┴──────────────────────┴───────────────────────┘
```

#### Performance par Classe

**NLTK NaiveBayesClassifier :**
| Classe | Precision | Recall | F1-Score | Support |
|--------|-----------|--------|----------|---------|
| Négatif | 0.91 | 0.81 | 0.86 | 300 |
| Positif | 0.83 | 0.92 | 0.87 | 299 |

**Scikit-learn ComplementNB :**
| Classe | Precision | Recall | F1-Score | Support |
|--------|-----------|--------|----------|---------|
| Négatif | 0.89 | 0.83 | 0.85 | 299 |
| Positif | 0.84 | 0.89 | 0.86 | 300 |

#### Performance du Modèle Scikit-learn NB

![Métriques sklearn NB](../Benchmark/outputs2/sklearn_nb_metrics.png)
*Figure 7 : Métriques de performance du modèle ComplementNB (Scikit-learn)*

#### Top N-Grammes Discriminants

![Top N-grammes](../Benchmark/outputs2/top_ngrams_features.png)
*Figure 8 : Top 15 N-grammes les plus discriminants pour chaque classe*

#### Matrice de Confusion - Scikit-learn NB

![Matrice de confusion sklearn NB](../Benchmark/outputs2/confusion_matrix_sklearn_nb.png)
*Figure 9 : Matrice de confusion du modèle ComplementNB (Scikit-learn)*

#### Visualisation Comparative NLTK vs Scikit-learn

![Comparaison NLTK vs Sklearn](../Benchmark/outputs2/nltk_vs_sklearn_comparison.png)
*Figure 10 : Comparaison des métriques et temps d'entraînement entre NLTK et Scikit-learn*

#### Matrice de Confusion - NLTK

![Matrice de confusion NLTK](../Benchmark/outputs2/confusion_matrix_nltk.png)
*Figure 11 : Matrice de confusion du modèle NLTK NaiveBayesClassifier*

#### Analyse

- **NLTK** : Meilleur recall pour les positifs (92%), bon pour détecter tous les cas positifs
- **Scikit-learn** : Performance plus équilibrée, ~7× plus rapide
- **Recommandation** : NLTK pour le prototypage, scikit-learn pour la production

### 7.3 Benchmark Scikit-learn vs MLxtend

#### Résultats Complets

| Modèle | Bibliothèque | Accuracy | Precision | Recall | F1-Score | Temps Train |
|--------|--------------|----------|-----------|--------|----------|-------------|
| Multinomial NB | sklearn | 0.8281 | 0.8298 | 0.8281 | 0.8279 | 0.008s |
| Logistic Regression | sklearn | 0.8364 | 0.8371 | 0.8364 | 0.8363 | 0.089s |
| Random Forest | sklearn | 0.8098 | 0.8107 | 0.8098 | 0.8096 | 1.245s |
| AdaBoost | sklearn | 0.8031 | 0.8058 | 0.8031 | 0.8027 | 0.892s |
| CART | sklearn | 0.7614 | 0.7622 | 0.7614 | 0.7613 | 0.156s |
| Hard Voting | mlxtend | 0.8364 | 0.8379 | 0.8364 | 0.8362 | 1.412s |
| **Soft Voting** | mlxtend | **0.8398** | **0.8415** | **0.8398** | **0.8395** | 1.523s |
| Stacking (LR meta) | mlxtend | 0.8314 | 0.8329 | 0.8314 | 0.8312 | 2.156s |
| Stacking (RF meta) | mlxtend | 0.8248 | 0.8267 | 0.8248 | 0.8244 | 2.845s |

![Benchmark sklearn vs MLxtend](../Benchmark/outputs2/benchmark_sklearn_vs_mlxtend.png)
*Figure 12 : Comparaison globale des performances entre scikit-learn et MLxtend*

#### Comparaison F1-Score par Modèle

![F1 Scores Comparison](../Benchmark/outputs2/f1_scores_comparison.png)
*Figure 13 : Comparaison des F1-Scores pour tous les modèles*

#### Temps d'Entraînement

![Training Time](../Benchmark/outputs2/training_time_comparison.png)
*Figure 14 : Comparaison des temps d'entraînement par modèle*

#### Matrices de Confusion des Meilleurs Modèles

![Confusion Matrix Best Models](../Benchmark/outputs2/confusion_matrix_best_models.png)
*Figure 15 : Matrices de confusion des meilleurs modèles (Multinomial NB vs Soft Voting)*

#### Statistiques Agrégées par Bibliothèque

| Bibliothèque | Accuracy Moyenne | F1 Moyenne | Temps Total |
|--------------|------------------|------------|-------------|
| Scikit-learn | 0.8078 | 0.8076 | 2.39s |
| MLxtend | 0.8331 | 0.8328 | 7.94s |

### 7.4 Analyse des Erreurs

#### Types d'Erreurs Identifiés

| Type d'Erreur | Exemple | Explication |
|---------------|---------|-------------|
| **Sarcasme** | "شكرا جزيلا على هذه الخدمة الرائعة!" (ironique) | Le modèle détecte des mots positifs |
| **Négation** | "الفيلم ليس جيدا" | La négation n'est pas bien capturée |
| **Dialecte** | "مش حلو أبدا" | Vocabulaire dialectal non reconnu |
| **Ambiguïté** | "مقبول" (acceptable) | Sentiment neutre ou faible |
| **Mixte** | "الطعام جيد لكن الخدمة سيئة" | Sentiments contradictoires |

#### Exemples de Mauvaises Classifications

```
Texte: "خدمة سيئة جدا ولن أعود مرة أخرى"
Vrai: Négatif | Prédit: Positif (NLTK)
Raison: Présence de mots neutres, négation mal gérée

Texte: "الجودة ممتازة والسعر مناسب"  
Vrai: Positif | Prédit: Négatif (sklearn)
Raison: Vocabulaire moins fréquent dans le corpus d'entraînement
```

---

## 8. Discussion

### 8.1 Interprétation des Résultats

#### Performance Globale

Les expérimentations démontrent que :

1. **Naïve Bayes** reste le modèle le plus performant pour la classification de texte arabe avec des N-grammes, atteignant jusqu'à **89.5% de F1-Score** avec la configuration optimisée.

2. Les **N-grammes hybrides** (mots + caractères) apportent un gain significatif de **+5-7%** par rapport aux N-grammes de mots seuls.

3. **AdaBoost** nécessite une réduction dimensionnelle (SVD) pour fonctionner efficacement sur les données textuelles sparse.

4. Les méthodes d'**ensemble (MLxtend)** offrent des gains modestes (+1-2%) au prix d'une complexité et d'un temps de calcul accrus.

#### Facteurs de Succès

| Facteur | Impact | Détail |
|---------|--------|--------|
| Prétraitement | ★★★★★ | Normalisation arabe cruciale |
| N-grammes de caractères | ★★★★☆ | Robustesse aux variantes |
| Stopwords enrichis | ★★★☆☆ | Réduction du bruit |
| Optimisation hyperparamètres | ★★★☆☆ | Gains incrémentaux |
| Méthodes d'ensemble | ★★☆☆☆ | Complexité vs performance |

### 8.2 Défis Linguistiques Rencontrés

#### 8.2.1 Variabilité Orthographique

Malgré la normalisation, certaines variations persistent :
- Translittération de mots étrangers
- Orthographe phonétique dans les dialectes
- Abréviations et argot internet

#### 8.2.2 Morphologie

Le système de racines arabes crée une dispersion du vocabulaire :
- كتب، كتاب، كاتب، مكتوب، مكتبة... partagent la même racine
- L'absence de stemmer limite la généralisation

#### 8.2.3 Négation

La négation en arabe peut être exprimée de multiples façons :
- لا، لم، لن، ما، ليس، غير...
- Position variable dans la phrase
- Les N-grammes (2,3) capturent partiellement ces patterns

### 8.3 Comparaison avec la Littérature

| Aspect | Notre Projet | Littérature |
|--------|--------------|-------------|
| Dataset | 2000 tweets | 1000-50000+ |
| Performance | 89.5% F1 | 80-92% F1 |
| Approche | N-grammes + ML | N-grammes, Deep Learning |
| Prétraitement | Personnalisé | Variable |

Notre approche atteint des performances comparables à la littérature tout en restant simple et interprétable.

### 8.4 Limitations

1. **Taille du dataset** : 2000 documents peuvent limiter la généralisation
2. **Dialectes limités** : Principalement MSA et jordanien
3. **Classification binaire** : Pas de classe neutre
4. **Contexte** : Les N-grammes ignorent le contexte global
5. **Sarcasme** : Difficile à détecter avec des features statistiques

---

## 9. Conclusion et Perspectives

### 9.1 Synthèse des Contributions

Ce projet a permis de :

✅ **Construire un pipeline de prétraitement** arabe robuste et reproductible

✅ **Démontrer l'efficacité** des N-grammes hybrides (mots + caractères) pour l'analyse de sentiments arabe

✅ **Comparer systématiquement** plusieurs algorithmes (NB, AdaBoost) et bibliothèques (NLTK, scikit-learn, MLxtend)

✅ **Atteindre 89.5% de F1-Score** avec Multinomial NB optimisé

✅ **Documenter les défis** spécifiques à la langue arabe et les solutions apportées

### 9.2 Recommandations Pratiques

| Cas d'Usage | Recommandation |
|-------------|----------------|
| **Prototypage rapide** | NLTK NaiveBayesClassifier |
| **Production** | scikit-learn ComplementNB ou MultinomialNB |
| **Performance maximale** | N-grammes hybrides + GridSearchCV |
| **Interprétabilité** | NB avec analyse des log-probabilités |
| **Données déséquilibrées** | ComplementNB |

### 9.3 Travaux Futurs

#### Court Terme
- Intégrer un **stemmer arabe** (ISRI, Farasa)
- Tester les **N-grammes de caractères (2-6)**
- Ajouter une **classe neutre** (classification ternaire)

#### Moyen Terme
- Utiliser des **embeddings arabes** pré-entraînés (AraVec)
- Implémenter **AraBERT** pour capturer le contexte
- Étendre le dataset avec des dialectes variés

#### Long Terme
- Déployer un **service web** d'analyse de sentiments
- Intégrer l'**analyse d'aspects** (aspect-based sentiment analysis)
- Développer des modèles **multilingues** (arabe + anglais)

### 9.4 Leçons Apprises

1. **Le prétraitement domine** : La qualité du nettoyage impacte plus que le choix du modèle
2. **Simple ≠ Faible** : Naïve Bayes reste compétitif face aux méthodes complexes
3. **Les caractères comptent** : Les N-grammes de caractères sont précieux pour l'arabe
4. **Benchmarker systématiquement** : Comparer plusieurs approches révèle des insights
5. **Documenter rigoureusement** : La reproductibilité est essentielle

---

## 10. Références Bibliographiques

### Articles Scientifiques

[1] Abdulla, N. A., Mahyoub, N. A., Shehab, M., & Al-Ayyoub, M. (2013). *Arabic Sentiment Analysis: Corpus-based and Lexicon-based*. IEEE Conference on Applied Electrical Engineering and Computing Technologies (AEECT).

[2] Rennie, J. D. M., Shih, L., Teevan, J., & Karger, D. R. (2003). *Tackling the Poor Assumptions of Naive Bayes Text Classifiers*. International Conference on Machine Learning (ICML).

[3] Friedman, J., Hastie, T., & Tibshirani, R. (2000). *Additive logistic regression: a statistical view of boosting*. Annals of Statistics, 28(2), 337-407.

[4] Habash, N. (2010). *Introduction to Arabic Natural Language Processing*. Morgan & Claypool Publishers.

[5] Al-Moslmi, T., Omar, N., Abdullah, S., & Albared, M. (2017). *Approaches to Cross-Domain Sentiment Analysis: A Systematic Literature Review*. IEEE Access, 5, 16173-16192.

[6] Antoun, W., Baly, F., & Hajj, H. (2020). *AraBERT: Transformer-based Model for Arabic Language Understanding*. LREC 2020 Workshop on Open-Source Arabic Corpora and Processing Tools.

[7] Duwairi, R., Marji, R., Sha'ban, N., & Rushaidat, S. (2014). *Sentiment Analysis in Arabic Tweets*. International Conference on Information and Communication Systems (ICICS).

### Ouvrages et Ressources

[8] Manning, C. D., Raghavan, P., & Schütze, H. (2008). *Introduction to Information Retrieval*. Cambridge University Press.

[9] Salton, G., & Buckley, C. (1988). *Term-weighting approaches in automatic text retrieval*. Information Processing & Management, 24(5), 513-523.

[10] Bird, S., Klein, E., & Loper, E. (2009). *Natural Language Processing with Python*. O'Reilly Media.

### Datasets et Outils

[11] UCI Machine Learning Repository. *Sentiment Labelled Sentences Dataset*. https://archive.ics.uci.edu/ml/datasets/Sentiment+Labelled+Sentences

[12] CAMeL Tools. *Collection of Arabic NLP Tools*. https://camel-tools.readthedocs.io

[13] Farasa. *Fast and Accurate Arabic Segmentation*. http://farasa.qcri.org

### Article de Référence du Projet

[14] *Implementation of Machine Learning Algorithms in Arabic Sentiment Analysis Using N-Gram Features*. (Voir `Paper/Implementation of Machine Learning Algorithms in Arabic Sentiment Analysis Using N-Gram Features.pdf`)

---

## 11. Annexes

### Annexe A : Structure du Projet

```
Arabic-Sentiment-Analysis/
│
├── arabic_sentiment_advanced.ipynb    # Notebook principal (optimisé)
├── requirements.txt                   # Dépendances Python
├── Readme.md                          # Documentation du projet
│
├── data/
│   ├── Positive/                      # 1000 fichiers .txt positifs
│   ├── Negative/                      # 1000 fichiers .txt négatifs
│   └── Data set Description.txt       # Description du dataset
│
├── Paper/
│   └── Implementation of Machine Learning Algorithms in Arabic 
│       Sentiment Analysis Using N-Gram Features.pdf
│
├── Benchmark/
│   ├── naif_bays_nltk.ipynb                          # Benchmark NLTK
│   ├── naif_bays_scikit-learn.ipynb                  # Benchmark sklearn
│   └── Scikit-learn vs MLxtend pour l'Analyse de Sentiments Arabe.ipynb
│
├── rapport/
│   └── rapport.md                     # Ce rapport
│
├── outputs/                           # Figures du notebook principal
│   ├── label_distribution.png
│   ├── text_length_distribution.png
│   ├── cv_comparison.png
│   ├── test_performance.png
│   ├── confusion_matrix_nb.png
│   └── confusion_matrix_ada.png
│
└── Benchmark/outputs2/                # Figures des benchmarks
    ├── nltk_vs_sklearn_comparison.png
    ├── confusion_matrix_nltk.png
    ├── confusion_matrix_sklearn_nb.png
    ├── top_ngrams_features.png
    ├── sklearn_nb_metrics.png
    ├── benchmark_sklearn_vs_mlxtend.png
    ├── f1_scores_comparison.png
    ├── training_time_comparison.png
    └── confusion_matrix_best_models.png
```

### Annexe B : Instructions de Reproductibilité

#### Prérequis

- Python 3.8+
- pip (gestionnaire de paquets)

#### Installation

```powershell
# 1. Cloner le repository
git clone https://github.com/regisx001/Arabic-Sentiment-Analysis.git
cd Arabic-Sentiment-Analysis

# 2. Créer un environnement virtuel
py -3 -m venv env
.\env\Scripts\Activate

# 3. Installer les dépendances
pip install -r requirements.txt

# 4. Lancer Jupyter
jupyter notebook
```

#### Dépendances (requirements.txt)

```
numpy>=1.24
pandas>=2.0
matplotlib>=3.7
seaborn>=0.12
scikit-learn>=1.3
jupyter>=1.0
nltk>=3.8
mlxtend>=0.22
```

### Annexe C : Échantillons de Données

#### Exemples de Textes Positifs

| # | Texte Original | Texte Nettoyé |
|---|----------------|---------------|
| 1 | هذا المنتج رائع جدا وأنصح به بشدة | المنتج رايع جدا وانصح بشده |
| 2 | الجودة ممتازة والسعر مناسب جداً | الجوده ممتازه والسعر مناسب جدا |
| 3 | خدمة عملاء احترافية ومميزة | خدمه عملاء احترافيه ومميزه |

#### Exemples de Textes Négatifs

| # | Texte Original | Texte Nettoyé |
|---|----------------|---------------|
| 1 | خدمة سيئة جدا ولن أعود مرة أخرى | خدمه سييه جدا لن اعود مره اخري |
| 2 | تجربة فاشلة ومضيعة للوقت والمال | تجربه فاشله ومضيعه للوقت والمال |
| 3 | المنتج لا يستحق هذا السعر إطلاقاً | المنتج لا يستحق السعر اطلاقا |

### Annexe D : Considérations Éthiques

#### Collecte des Données
- Les données Twitter ont été collectées en respectant les conditions d'utilisation de la plateforme
- Aucune information personnelle identifiable n'est stockée
- Les données sont utilisées uniquement à des fins de recherche académique

#### Biais Potentiels
- Le dataset reflète principalement le dialecte jordanien
- La distribution équilibrée (50/50) ne reflète pas nécessairement la distribution réelle des sentiments
- Les annotateurs peuvent avoir introduit des biais subjectifs

#### Utilisation Responsable
- Les modèles développés ne doivent pas être utilisés pour la surveillance de masse
- L'analyse de sentiments peut être manipulée et ne doit pas être l'unique base de décision
- Les résultats doivent être interprétés avec prudence dans des contextes sensibles

### Annexe E : Glossaire

| Terme | Définition |
|-------|------------|
| **N-gramme** | Séquence contiguë de N éléments (mots ou caractères) |
| **TF-IDF** | Term Frequency-Inverse Document Frequency, méthode de pondération |
| **Tashkeel** | Diacritiques arabes (voyelles courtes, shadda, etc.) |
| **Tatweel/Kashida** | Caractère d'élongation décorative en arabe |
| **MSA** | Modern Standard Arabic, arabe littéraire moderne |
| **ComplementNB** | Variante de Naïve Bayes utilisant le complément des classes |
| **SVD** | Singular Value Decomposition, technique de réduction dimensionnelle |
| **Stacking** | Méthode d'ensemble empilant des classifieurs avec un méta-classifieur |

---



*© 2025 - Projet Arabic Sentiment Analysis*


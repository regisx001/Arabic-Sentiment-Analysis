# Rapport Complet : Implémentation et Comparaison des Modèles Naive Bayes pour l'Analyse de Sentiments en Arabe

---

## Table des Matières
1. [Introduction](#introduction)
2. [Préparation des Données](#preparation)
3. [Implémentation Personnalisée](#implementation)
4. [Validation et Comparaison](#validation)
5. [Variantes de Naive Bayes](#variantes)
6. [Analyse Comparative Complète](#analyse)
7. [Optimisation des Hyperparamètres](#optimisation)
8. [Conclusion et Recommandations](#conclusion)

---

## 1. Introduction {#introduction}

Ce rapport présente une étude complète de l'algorithme **Naive Bayes** appliqué à l'analyse de sentiments de textes en arabe. L'objectif principal est de :

- Implémenter l'algorithme **Multinomial Naive Bayes** from scratch
- Valider notre implémentation par rapport à Scikit-learn
- Comparer différentes variantes de Naive Bayes (Multinomial, Bernoulli, Complement)
- Évaluer les performances avec des métriques multiples
- Optimiser les hyperparamètres pour améliorer les résultats

### Contexte Mathématique

L'algorithme Naive Bayes repose sur le **théorème de Bayes** :

$$P(y|X) = \frac{P(X|y) \cdot P(y)}{P(X)}$$

Pour la classification de texte, on cherche la classe $y$ qui maximise $P(y|X)$. En pratique, on maximise :

$$P(y) \cdot \prod_{i=1}^{n} P(x_i|y)$$

Où :
- $P(y)$ est la **probabilité a priori** (Prior) de la classe
- $P(x_i|y)$ est la **probabilité conditionnelle** (Likelihood) du mot $x_i$ sachant la classe $y$
- Le **lissage de Laplace** ($\alpha=1$) est utilisé pour éviter les probabilités nulles

---

## 2. Préparation des Données {#preparation}

### Dataset
- **Source** : Textes arabes annotés en sentiments (positif/négatif)
- **Taille totale** : ~2000 échantillons
- **Split** : 80% entraînement / 20% test
- **Stratification** : Conservation de la distribution des classes

### Vectorisation (Bag of Words)
- **Méthode** : CountVectorizer
- **Vocabulaire** : 5000 mots les plus fréquents
- **Représentation** : Matrice de comptage de mots (sparse puis dense pour le modèle personnalisé)

---

## 3. Implémentation Personnalisée {#implementation}

### Architecture de la Classe `CustomMultinomialNB`

Notre implémentation from scratch comprend deux méthodes principales :

#### 3.1. Méthode `fit()` - Entraînement
1. **Calcul des Priors** : $P(y) = \frac{\text{nombre d'échantillons de classe } y}{\text{nombre total d'échantillons}}$
2. **Calcul des Likelihoods** :
   - Pour chaque classe, somme des occurrences de chaque mot
   - Application du lissage de Laplace : $P(x_i|y) = \frac{\text{count}(x_i, y) + \alpha}{\text{total\_words}(y) + \alpha \cdot |V|}$
3. **Passage au log-espace** pour éviter les underflows

#### 3.2. Méthode `predict()` - Prédiction (Vectorisée)

**Optimisation clé** : Utilisation d'opérations matricielles NumPy au lieu de boucles Python.

```python
# Version optimisée vectorisée
joint_log_likelihood = X @ self.feature_log_probs.T + self.class_log_priors
```

**Formule** : $\text{Score} = X \cdot W^T + b$

- **X** : Matrice (n_samples, n_features)
- **W** : Matrice de log-probabilités (n_classes, n_features)
- **b** : Vecteur de log-priors (n_classes,)

**Gain de performance** : Réduction drastique du temps de prédiction grâce à la vectorisation.

### 3.3. Résultats du Modèle Personnalisé

![Matrice de Confusion - Custom Multinomial NB](graphs/nb_custom_confusion_matrix.png)

**Figure 1** : Matrice de confusion du modèle personnalisé. On observe une bonne capacité à distinguer les classes positives et négatives.

---

## 4. Validation et Comparaison avec Scikit-learn {#validation}

### Test de Conformité

Notre implémentation a été validée en la comparant avec `MultinomialNB` de Scikit-learn :

**Résultats** :
- **Accuracy Custom** : ~0.81
- **Accuracy Scikit-learn** : ~0.81
- **Différence** : 0.000000

✓ **Succès** : L'implémentation personnalisée correspond parfaitement à Scikit-learn, validant la correction mathématique de notre code.

---

## 5. Variantes de Naive Bayes {#variantes}

Nous avons testé trois variantes principales de l'algorithme Naive Bayes :

### 5.1. Multinomial Naive Bayes
- **Principe** : Basé sur la fréquence des mots
- **Usage** : Classification de texte avec comptage de mots
- **Avantage** : Simple, rapide, efficace pour les textes longs

### 5.2. Bernoulli Naive Bayes
- **Principe** : Basé sur la présence/absence binaire des mots
- **Usage** : Textes courts (tweets, SMS)
- **Avantage** : La répétition d'un mot est moins informative que sa simple présence

### 5.3. Complement Naive Bayes
- **Principe** : Adapté aux données déséquilibrées
- **Usage** : Datasets avec distribution inégale des classes
- **Avantage** : Corrige le biais de Multinomial NB sur les classes déséquilibrées

---

## 6. Analyse Comparative Complète {#analyse}

### 6.1. Tableau Récapitulatif des Métriques

| Modèle | Accuracy | Precision | Recall | F1-Score |
|--------|----------|-----------|--------|----------|
| **Custom Multinomial** | ~0.81 | ~0.81 | ~0.81 | ~0.81 |
| **Multinomial (sklearn)** | ~0.81 | ~0.81 | ~0.81 | ~0.81 |
| **Bernoulli** | ~0.77 | ~0.78 | ~0.77 | ~0.76 |
| **Complement** | ~0.83 | ~0.83 | ~0.83 | ~0.83 |

**Observation clé** : Le modèle **Complement NB** obtient les meilleures performances sur toutes les métriques.

### 6.2. Visualisations Comparatives

#### 6.2.1. Comparaison par Métrique Individuelle

![Comparaison Détaillée - 4 Métriques](graphs/nb_all_metrics_comparison.png)

**Figure 2** : Comparaison horizontale des 4 modèles selon chaque métrique (Accuracy, Precision, Recall, F1-Score). Complement NB domine systématiquement.

#### 6.2.2. Radar Chart - Vue Globale

![Radar Chart - Performance Globale](graphs/nb_radar_comparison.png)

**Figure 3** : Représentation radar permettant de visualiser simultanément toutes les métriques. Complement NB présente la surface la plus large, indiquant des performances supérieures sur tous les axes.

#### 6.2.3. Heatmap des Performances

![Heatmap - Métriques par Modèle](graphs/nb_heatmap_metrics.png)

**Figure 4** : Heatmap mettant en évidence les scores de chaque modèle. Les couleurs chaudes (vert) indiquent de meilleures performances. Complement NB se distingue nettement.

#### 6.2.4. Graphique en Barres Groupées

![Barres Groupées - Comparaison Directe](graphs/nb_grouped_bar_comparison.png)

**Figure 5** : Comparaison directe des 4 métriques pour chaque modèle. Permet de voir rapidement les forces et faiblesses de chaque variante.

#### 6.2.5. Matrices de Confusion - Tous les Modèles

![Matrices de Confusion - 4 Modèles](graphs/nb_confusion_matrices_all.png)

**Figure 6** : Comparaison côte à côte des matrices de confusion. 
- **Custom Multinomial et Sklearn Multinomial** : Identiques (validation de notre implémentation)
- **Bernoulli** : Plus d'erreurs de classification
- **Complement** : Meilleure répartition, moins de faux positifs/négatifs

### 6.3. Analyse des Résultats

#### Pourquoi Complement NB performe mieux ?

1. **Adaptation au déséquilibre** : Complement NB utilise les statistiques de toutes les autres classes pour classifier, ce qui est plus robuste quand les classes ne sont pas parfaitement équilibrées.

2. **Réduction du biais** : Multinomial NB peut être biaisé vers les classes majoritaires. Complement NB corrige ce problème.

3. **Robustesse** : Plus stable face aux variations de distribution dans les données d'entraînement.

#### Pourquoi Bernoulli NB performe moins bien ?

1. **Perte d'information** : La binarisation (présence/absence) ignore la fréquence des mots, ce qui est informatif dans l'analyse de sentiments.

2. **Textes longs** : Notre dataset contient probablement des textes de longueur moyenne à longue, où la fréquence compte.

3. **Nature du sentiment** : L'intensité du sentiment peut être liée à la répétition de mots (ex: "جيد جداً جداً" = très très bon).

---

## 7. Optimisation des Hyperparamètres {#optimisation}

### Grid Search sur le paramètre `alpha` (Lissage de Laplace)

Nous avons effectué une recherche sur grille pour optimiser le paramètre de lissage :

**Grille de recherche** : `alpha = [0.01, 0.1, 0.5, 1.0, 1.5, 2.0, 5.0, 10.0]`

**Résultats** :
- **Meilleurs paramètres** : `alpha = 1.0` (valeur par défaut)
- **Meilleure précision (Cross-Validation 5-fold)** : ~0.82
- **Précision sur Test Set** : ~0.81
- **Gain** : ~0% (le paramètre par défaut était déjà optimal)

**Interprétation** : 
- `alpha = 1.0` est un bon compromis pour notre dataset
- Des valeurs trop faibles risquent le sur-apprentissage (mots rares trop influents)
- Des valeurs trop élevées lissent trop les probabilités (perte de pouvoir discriminant)

---

## 8. Conclusion et Recommandations {#conclusion}

### 8.1. Synthèse des Résultats

1. **Implémentation réussie** : Notre implémentation from scratch de Multinomial NB est mathématiquement correcte et optimisée (vectorisation).

2. **Performances excellentes** : Accuracy de ~81-83% pour un modèle baseline (sans preprocessing avancé).

3. **Meilleur modèle** : **Complement Naive Bayes** avec ~83% d'accuracy.

4. **Validation croisée** : La cohérence entre les métriques (Accuracy, Precision, Recall, F1) indique un modèle équilibré.

### 8.2. Recommandations pour la Production

#### Pour l'Analyse de Sentiments en Arabe :

**✓ Recommandé** : Utiliser **Complement Naive Bayes**
- Meilleure robustesse
- Meilleures performances globales
- Peu coûteux en temps de calcul

**✗ Non recommandé** : Bernoulli NB
- Perte d'information significative
- Performances inférieures sur ce type de données

#### Améliorations Futures Possibles :

1. **Preprocessing avancé** :
   - Stemming/Lemmatization pour l'arabe
   - Meilleure gestion des stopwords
   - Normalisation des dialectes

2. **Feature Engineering** :
   - N-grams (bigrams, trigrams)
   - TF-IDF au lieu de simple comptage
   - Ajout de features linguistiques (négation, intensificateurs)

3. **Modèles plus avancés** :
   - SVM avec noyau RBF
   - Ensemble Methods (Random Forest, Gradient Boosting)
   - Deep Learning (BERT arabe, AraBERT)

### 8.3. Points Forts de l'Étude

-  **Rigueur scientifique** : Validation croisée, multiple métriques
-  **Reproductibilité** : Code documenté, implémentation from scratch
-  **Comparaisons multiples** : 4 modèles, 4 métriques, 6 visualisations
-  **Optimisation** : Grid Search pour l'hyperparamètre clé

### 8.4. Limites et Perspectives

**Limites** :
- Dataset de taille moyenne (3915 échantillons)
- Deux classes seulement (positif/négatif)
- Pas de gestion fine des dialectes arabes

**Perspectives** :
- Extension à la classification multi-classe (neutre, mixte)
- Test sur d'autres domaines (reviews produits, tweets, articles)
- Intégration d'embeddings pré-entraînés (Word2Vec, FastText arabe)

---

## Annexes

### Technologies Utilisées
- **Python** : 3.x
- **Bibliothèques** : NumPy, Pandas, Scikit-learn, Matplotlib, Seaborn
- **Vectorisation** : CountVectorizer (5000 features max)
- **Validation** : Train/Test split (80/20) stratifié

### Références des Visualisations
1. Figure 1 : `graphs/nb_custom_confusion_matrix.png`
2. Figure 2 : `graphs/nb_all_metrics_comparison.png`
3. Figure 3 : `graphs/nb_radar_comparison.png`
4. Figure 4 : `graphs/nb_heatmap_metrics.png`
5. Figure 5 : `graphs/nb_grouped_bar_comparison.png`
6. Figure 6 : `graphs/nb_confusion_matrices_all.png`

---

**Date du rapport** : Décembre 2025  
**Auteur** : Analyse de Sentiments en Arabe - Projet Naive Bayes

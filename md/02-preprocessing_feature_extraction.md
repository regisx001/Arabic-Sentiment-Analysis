# Rapport de Prétraitement et d'Extraction de Caractéristiques

Ce document résume les étapes effectuées dans le notebook `02-preprocessing_feature_extraction.ipynb` pour préparer les données de sentiment arabe pour la modélisation.

## 1. Chargement et Nettoyage Initial

Nous avons chargé le dataset fusionné `arabic_sentiments.csv` qui contient les données textuelles et leurs étiquettes de sentiment (0 pour négatif, 1 pour positif).

## 2. Prétraitement Avancé

Pour améliorer la qualité des caractéristiques extraites, nous avons appliqué un pipeline de prétraitement rigoureux :

1.  **Suppression du Bruit** : Élimination des URLs, emails, et mentions.
2.  **Suppression des Nombres** : Retrait des chiffres occidentaux et arabes.
3.  **Filtrage des Caractères** : Conservation uniquement du script arabe (suppression des émojis et caractères latins).
4.  **Normalisation** :
    *   Unification des formes d'Alef (أ, إ, آ -> ا).
    *   Unification de Taa Marbuta (ة -> ه) et Alif Maqsura (ى -> ي).
    *   Suppression des diacritiques (Tashkeel) et des allongements (Tatweel).
5.  **Suppression des Stopwords** : Élimination des mots vides (ex: "de", "et") en utilisant une liste normalisée pour gérer les variations orthographiques.

## 3. Extraction de Caractéristiques (N-Grams)

Nous avons utilisé `TfidfVectorizer` pour transformer le texte nettoyé en vecteurs numériques. Nous avons extrait :

*   **Unigrams (1-gram)** : Mots individuels.
*   **Bigrams (2-gram)** : Paires de mots consécutifs.
*   **Trigrams (3-gram)** : Triplets de mots consécutifs.
*   **Combinaison** : Unigrams + Bigrams (souvent la plus performante pour la classification).

## 4. Analyse Visuelle des Termes Fréquents

Nous avons analysé les termes les plus fréquents pour chaque classe afin de valider notre nettoyage et comprendre les indicateurs de sentiment.

### Unigrams (Mots Uniques)

**Classe Positive :**
![Top Unigrams Positive](graphs/unigrams_pos.png)

**Classe Négative :**
![Top Unigrams Negative](graphs/unigrams_neg.png)

### Bigrams (Paires de Mots)

**Classe Positive :**
![Top Bigrams Positive](graphs/bigrams_pos.png)

**Classe Négative :**
![Top Bigrams Negative](graphs/bigrams_neg.png)

## 5. Sauvegarde des Données

Les données prétraitées ont été sauvegardées dans `data/arabic_sentiments_processed.csv` pour être utilisées dans les étapes de modélisation (Naive Bayes et AdaBoost).

## Conclusion

Les données sont maintenant propres et vectorisées. Les matrices de caractéristiques (TF-IDF) sont prêtes à être utilisées pour entraîner les modèles de classification (Naive Bayes et AdaBoost).

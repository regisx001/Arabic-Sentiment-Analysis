# Nettoyage et Préparation des Données - Analyse des Sentiments Arabes

## Projet
Implémentation des Techniques d'Apprentissage Automatique dans l'Analyse des Sentiments Arabes Utilisant les Caractéristiques N-Gram

## Objectif
Nettoyer et préparer un ensemble de données de sentiments en arabe pour l'entraînement des modèles Naive Bayes et AdaBoost.

---

## Sources de Données

### Dossiers Structurés
- **Emplacement**: `raw data/1/`
- **Structure**: 
  - `Negative/` - fichiers .txt contenant des textes négatifs
  - `Positive/` - fichiers .txt contenant des textes positifs
- **Format**: Un texte par fichier
- **Volume**: ~2000 textes

---

## Étapes de Traitement

### 1. Chargement des Données
- Lecture de tous les fichiers .txt des dossiers Negative et Positive
- Association automatique des labels (pos/neg) selon le dossier source
- Création d'un DataFrame initial

### 2. Nettoyage du Texte
Chaque texte subit les transformations suivantes:
- Conversion des sauts de ligne en espaces
- Suppression des espaces multiples
- Suppression des URLs (http, https, www)
- Suppression des adresses e-mail
- Suppression des mentions Twitter (@username)
- Suppression des entités HTML (&#..;, &..;)
- Suppression des caractères spéciaux (préservation des caractères arabes et ponctuation de base)
- Normalisation des espaces

### 3. Suppression des Doublons
- Identification des textes identiques après nettoyage
- Conservation de la première occurrence
- Suppression des doublons

### 4. Encodage des Classes
- Conversion des labels textuels en valeurs binaires
- `pos` → `1` (positif)
- `neg` → `0` (négatif)

---

## Résultat Final

### Structure du Dataset
**Fichier de sortie**: `data/arabic_sentiments.csv`

**Colonnes**:
- `text`: Texte arabe nettoyé et normalisé
- `class`: Classe binaire (0 = négatif, 1 = positif)

### Statistiques
- **Total d'enregistrements**: ~2000
- **Après nettoyage**: ~1980 (après suppression des doublons et textes vides)
- **Distribution**: Approximativement équilibrée entre classes positives et négatives

### Qualité des Données
- Pas de valeurs manquantes
- Pas de doublons
- Textes normalisés et prêts pour l'extraction de caractéristiques
- Format unifié et cohérent

---

## Utilisation

Le dataset nettoyé est prêt pour:
1. Extraction des caractéristiques N-Gram (unigram, bigram, trigram)
2. Entraînement du modèle Naive Bayes
3. Entraînement du modèle AdaBoost
4. Évaluation et comparaison des performances

---

## Notes Techniques

### Encodage
- UTF-8 pour supporter les caractères arabes
- Préservation complète du script arabe durant le nettoyage

### Format de Sortie
- CSV standard avec en-tête
- Pas d'index
- Compatible avec pandas, scikit-learn, et autres bibliothèques ML

### Reproductibilité
- Tri des fichiers pour assurer un ordre cohérent
- Gestion d'erreurs pour les fichiers problématiques
- Logs détaillés du processus de chargement

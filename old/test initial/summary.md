# Project File Summaries


## Readme.md
- Purpose: High-level project overview and quick-start info.
- Contents: Brief description of Arabic sentiment analysis using N-gram features; datasets referenced (Twitter, UCI); models (Naïve Bayes, AdaBoost); project structure and usage pointing to the main notebook.
- Notes: Serves as an entry point for readers unfamiliar with the repo.

## requirements.txt
- Purpose: Python dependencies.
- Contents: numpy, pandas, matplotlib, seaborn, scikit-learn, jupyter (version ranges suitable for Python 3.8+).
- Notes: Minimal set to run the notebooks and generate plots.

## data/Data set Description.txt
- Purpose: Official description of the Twitter Arabic Sentiment dataset.
- Contents: 2000 total tweets (1000 positive, 1000 negative); annotation methodology by native speakers with tie-breaker; key statistics (avg words/characters per class); balanced class distribution; target attribute definition.
- Notes: Confirms dataset balance and multilingual/dialect mix (MSA + Jordanian).

## Paper/Implementation of Machine Learning Algorithms in Arabic Sentiment Analysis Using N-Gram Features.pdf
- Purpose: Reference paper included with the repository.
- Contents: PDF aligned with the project topic: Arabic sentiment analysis with N-gram features and ML algorithms.
- Notes: Cited in the rapport as a primary reference.

## arabic_sentiment_analysis.ipynb
- Purpose: Main analysis notebook implementing end-to-end pipeline.
- Contents:
  - Data loading from `data/Positive` and `data/Negative` (robust multi-encoding reader).
  - Preprocessing: diacritics removal, normalization of Arabic letters (أ/إ/آ→ا, ة→ه, ى→ي), tatweel removal, URL/punctuation/digit cleanup, light stop-word filtering.
  - Feature engineering: TF-IDF word N-grams (1–2 or 1–3), optional SVD.
  - Models: Decision Tree (CART), MultinomialNB, AdaBoost (with SVD + scaling).
  - Evaluation: classification report, confusion matrices, results aggregation; extraction of top positive/negative n-grams from NB; AdaBoost feature importances.
- Notable metrics (illustrative from notebook text): NB F1 ≈ 0.83; AdaBoost ≈ 0.80; CART lower and prone to overfitting.

## bays-naif/naif_bays_nltk.txt
- Purpose: NLTK NaiveBayesClassifier implementation report (comparative with scikit-learn).
- Contents:
  - Dataset stats (~1996 docs after filtering), 70/30 split, preprocessing steps identical to main pipeline.
  - Features: binary presence for n-grams (1–3) via dictionary features.
  - Results: Accuracy ≈ 0.866; F1 ≈ 0.873; recall for positive class high (~0.92); training time ~0.36s.
  - Discussion: interpretability via `show_most_informative_features()`, strengths vs weaknesses vs sklearn.

## bays-naif/naif_bays_scikit-learn.txt
- Purpose: Scikit-learn ComplementNB report.
- Contents:
  - Pipeline: TF-IDF (1–3) with up to ~15k features; ComplementNB (alpha~0.5).
  - Results: F1 ~0.84–0.85; accuracy ~0.84–0.86; faster training (~0.05s) than NLTK NB.
  - Visual placeholders: confusion matrix, performance comparison, top n-grams.
  - Discussion: trade-offs vs NLTK NB; scalability and production readiness.

## bays-naif/nltk_vs_scikitlearn.txt
- Purpose: Head-to-head comparison summary.
- Contents:
  - Tabulated metrics: NLTK NB accuracy 86.64% vs sklearn ComplementNB 85.98%; F1 87.34% vs 85.96%; ~7x training speed advantage for sklearn.
  - Technical differences: binary dict vs TF-IDF sparse features; smoothing; interpretability; pipelines.
  - Recommendations: NLTK for prototyping/interpretability; sklearn for production/scalability.

## rapport/Arabic_Sentiment_Analysis_NGram_Rapport.md
- Purpose: Comprehensive academic rapport (30+ pages) meeting course/publishing standards.
- Contents:
  - Title page, abstract, introduction, literature review, methodology, experimental setup, results & analysis, discussion, conclusion & future work, references, appendices.
  - Arabic-specific preprocessing code snippets and sklearn pipelines (NB and AdaBoost with SVD).
  - Image placeholders (performance comparison, n-gram impact, confusion matrices, word clouds, training curves).
  - Extended chapters covering Arabic NLP characteristics, dataset engineering, deep feature engineering, modeling alternatives, robustness and error analysis, deployment ethics, and reproducibility.
- Notes: Cites the included paper and dataset description; includes ethics and data availability sections.


# 🔍 Détecteur de Faux Avis Amazon — Machine Learning & NLP

> Projet Data Science — Classification de texte avec Python  
> **Objectif : Détecter automatiquement les faux avis générés par ordinateur sur Amazon**

---

## 📌 Pourquoi ce projet ?

Les faux avis sur les plateformes e-commerce représentent un problème majeur : ils trompent les consommateurs et faussent la concurrence. Ce projet simule ce qu'une équipe data ferait concrètement pour attaquer ce problème : analyser des données réelles, entraîner un modèle de Machine Learning, et évaluer ses performances.

C'est un projet de bout en bout : de la donnée brute jusqu'à un modèle capable de prédire si un avis est authentique ou non.

---

## 🎯 Objectif

Construire un **modèle de classification binaire** capable de distinguer :
- Les avis **OR** (Original) → vrais avis écrits par des humains
- Les avis **CG** (Computer Generated) → faux avis générés automatiquement

---

## 📂 Dataset

- **Source** : [Kaggle — Fake Reviews Dataset](https://www.kaggle.com/datasets/mexwell/fake-reviews-dataset)
- **Taille** : 40 432 avis
- **Équilibre** : 50% vrais (OR) / 50% faux (CG) — dataset parfaitement équilibré
- **Colonnes** :

| Colonne | Description |
|---|---|
| `category` | Catégorie du produit Amazon |
| `rating` | Note donnée (1 à 5 étoiles) |
| `label` | OR (vrai) ou CG (faux) — **la cible à prédire** |
| `text_` | Contenu textuel de l'avis |

---

## 🛠️ Librairies utilisées

| Librairie | Acronyme / Nom complet | Rôle dans ce projet |
|---|---|---|
| `pandas` | **Pan**el **Da**ta **S**tructures | Charger, explorer et manipuler le dataset sous forme de tableau (DataFrame) |
| `matplotlib` | **Mat**hematical **Plot**ting **Lib**rary | Créer des graphiques et visualisations |
| `seaborn` | — (nommé d'après un personnage de TV) | Créer des graphiques statistiques plus esthétiques, basé sur matplotlib |
| `nltk` | **N**atural **L**anguage **T**ool**k**it | Traiter le texte : supprimer les stopwords, tokeniser les phrases |
| `scikit-learn` | **Sci**entific **Learn**ing | Transformer le texte en chiffres (TF-IDF) et entraîner les modèles ML |
| `string` | — (librairie standard Python) | Manipuler les chaînes de caractères, supprimer la ponctuation |
| `warnings` | — (librairie standard Python) | Masquer les messages d'avertissement non critiques |

---

## 📖 Lexique des acronymes

| Acronyme | Signification | Explication simple |
|---|---|---|
| **NLP** | Natural Language Processing | Traitement automatique du langage humain par un ordinateur |
| **ML** | Machine Learning | Apprentissage automatique — le modèle apprend à partir des données |
| **TF-IDF** | Term Frequency — Inverse Document Frequency | Technique qui transforme du texte en chiffres en mesurant l'importance de chaque mot |
| **OR** | Original Review | Vrai avis écrit par un humain |
| **CG** | Computer Generated | Faux avis généré automatiquement par un algorithme |
| **DataFrame** | — | Tableau de données manipulé avec Pandas (comme un Excel en Python) |
| **Stopwords** | — | Mots vides et inutiles (the, is, and, a...) qui n'apportent pas de sens |
| **Tokenisation** | — | Découper un texte en unités (mots ou phrases) |
| **AUC-ROC** | Area Under the Curve — Receiver Operating Characteristic | Mesure de performance d'un modèle de classification (plus proche de 1 = meilleur) |

---

## 🔄 Étapes du projet

### ✅ Étape 1 — Chargement du dataset
Importation du fichier CSV avec Pandas. Vérification des dimensions, des colonnes et des premières lignes.

```python
df = pd.read_csv("fake_reviews_dataset.csv")
print(df.shape)  # (40432, 4)
df.head()
```

---

### ✅ Étape 2 — Exploration des données (EDA)
Analyse de la distribution des labels, détection des valeurs manquantes, et analyse de la longueur des avis.

**Insight clé découvert :**
> Les faux avis (CG) font en moyenne **305 caractères** contre **397 caractères** pour les vrais (OR). Les faux avis sont 30% plus courts — un signal utile pour le modèle.

---

### ✅ Étape 3 — Nettoyage du texte (Preprocessing)
Transformation du texte brut en texte propre exploitable par le modèle :

1. **Mise en minuscule** → "Love" et "love" deviennent identiques
2. **Suppression de la ponctuation** → les virgules, points, ! n'apportent pas de sens
3. **Suppression des stopwords** → on retire les mots vides comme "the", "and", "is"

**Exemple :**
```
AVANT : "Love this! Well made, sturdy, and very comfortable."
APRÈS : "love well made sturdy comfortable"
```

---

### ⏳ Étape 4 — Vectorisation TF-IDF
Transformation du texte propre en vecteurs numériques que le modèle peut comprendre.  
Le TF-IDF attribue un score à chaque mot selon sa fréquence dans un avis et sa rareté dans l'ensemble du dataset.

---

### ⏳ Étape 5 — Entraînement du modèle
Test de deux modèles de classification :
- **Régression Logistique** — modèle simple, rapide et interprétable
- **Random Forest** — modèle plus complexe basé sur des arbres de décision

---

### ⏳ Étape 6 — Évaluation des résultats
Analyse des performances via :
- **Matrice de confusion** — visualise les vrais positifs, faux positifs, etc.
- **Précision et Recall** — mesures de performance sur chaque classe
- **Courbe ROC / AUC** — évaluation globale du modèle

---

## 📊 Résultats attendus

| Modèle | Précision estimée |
|---|---|
| Régression Logistique | ~87% |
| Random Forest | ~85-88% |

---

## 🚀 Ce que j'aurais fait avec plus de temps

- **Fine-tuning BERT** via Hugging Face pour capturer le contexte sémantique des phrases
- **Déploiement FastAPI** : une API REST qui prend un avis en entrée et retourne une probabilité de faux
- **Explainabilité SHAP** : pour comprendre pourquoi le modèle prédit un faux avis sur un cas précis

---

## 📁 Structure du projet

```
projet_faux_avis/
│
├── fake_reviews_dataset.csv      # Dataset brut (Kaggle)
├── detection_faux_avis.ipynb     # Notebook principal
└── README.md                     # Ce fichier
```

---

## 👤 Auteur

Projet réalisé dans le cadre d'une candidature en alternance **IA & Data**.  
Stack : Python · Pandas · NLTK · Scikit-learn · Matplotlib · Seaborn

# Reconnaissance de l'alphabet de la langue des signes avec un CNN

## 1. Présentation du projet

Ce projet consiste à développer un système intelligent capable de reconnaître les lettres de l'alphabet de la langue des signes américaine (ASL) à l'aide d'un réseau de neurones convolutif (CNN).

Le système utilise une caméra pour capturer les signes réalisés avec la main et affiche la lettre prédite en temps réel.

## 2. Objectifs du projet

- Explorer et analyser un dataset d'images ASL.
- Préparer et prétraiter les images pour le modèle.
- Utiliser un réseau de neurones convolutif (CNN) pour la reconnaissance des signes.
- Collecter des images personnelles à l'aide d'une webcam.
- Reconnaître les lettres de l'alphabet ASL en temps réel.

## 3. Dataset utilisé

Le projet utilise le dataset ASL Alphabet.

Il contient 29 classes :
- Les 26 lettres de l'alphabet (A à Z).
- `del` : suppression.
- `nothing` : absence de signe.
- `space` : espace.

L'exploration du dataset a permis d'identifier :
- Nombre de classes : 29.
- Nombre d'images par classe : 3 000.
- Nombre total d'images : 87 000.

Le dataset doit être téléchargé séparément et placé dans le dossier `data/asl_alphabet_train/`.

## 4. Technologies utilisées

- **Python** : langage de programmation.
- **TensorFlow / Keras** : création et utilisation du modèle CNN.
- **OpenCV** : traitement des images et accès à la webcam.
- **NumPy** : manipulation des données numériques.
- **Pandas** : manipulation des données.
- **Matplotlib** : visualisation des données.
- **Scikit-learn** : séparation des données.
- **Jupyter Notebook** : exploration du dataset.

## 5. Organisation du projet

```text
cnn-langue-des-signes/
│
├── data/
│   └── asl_alphabet_train/
│
├── models/
│   ├── classes.npy
│   └── modele_final_perso3.keras
│
├── notebooks/
│   └── 01_exploration.ipynb
│
├── src/
│   ├── collecte.py
│   ├── pretraitement.py
│   └── demo.py
│
├── requirements.txt
└── README.md
```

## 6. Installation du projet

### Prérequis

- Python 3.11
- Une webcam pour la démonstration en temps réel.
- Git.

### Récupération du projet

```bash
git clone https://github.com/evanescencee/cnn-langue-des-signes.git
```

Accéder au dossier :

```bash
cd cnn-langue-des-signes
```

### Création de l'environnement virtuel

```bash
py -3.11 -m venv .venv
```

Activation sous Windows PowerShell :

```powershell
.\.venv\Scripts\Activate.ps1
```

### Installation des dépendances

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 7. Fonctionnement du projet

### 7.1 Exploration des données

Le notebook `notebooks/01_exploration.ipynb` permet de :
- Charger le dataset.
- Compter les images de chaque classe.
- Visualiser la répartition des classes.
- Afficher des exemples d'images.

Pour lancer Jupyter :

```bash
jupyter notebook
```

Ouvrir ensuite le notebook `notebooks/01_exploration.ipynb`.

### 7.2 Prétraitement des images

Le fichier `src/pretraitement.py` contient deux fonctions principales :

- `pretraiter_image()` : redimensionne chaque image en 64 × 64 pixels et normalise les valeurs des pixels entre 0 et 1.
- `preparer_donnees()` : prépare les images et sépare les données en trois ensembles :
  - 70 % pour l'entraînement.
  - 15 % pour la validation.
  - 15 % pour le test.

### 7.3 Collecte des images personnelles

Le fichier `src/collecte.py` permet de collecter des images de signes avec la webcam.

Les commandes disponibles sont :
- Touches A à Z : sélectionner une lettre.
- Touche 0 : sélectionner `nothing`.
- Touche 1 : sélectionner `del`.
- Touche 2 : sélectionner `space`.
- Barre ESPACE : démarrer ou arrêter l'enregistrement.
- Touche ÉCHAP : quitter.

Les images collectées sont enregistrées dans le dossier `data_perso3/`.

Pour lancer la collecte :

```bash
python src/collecte.py
```

### 7.4 Reconnaissance des signes en temps réel

Le fichier `src/demo.py` permet d'utiliser le modèle CNN avec la webcam.

Le programme :
1. Ouvre la webcam.
2. Affiche une zone de capture pour placer la main.
3. Prépare l'image pour le modèle.
4. Effectue une prédiction.
5. Affiche la lettre reconnue et le niveau de confiance.

Le programme utilise le modèle `models/modele_final_perso3.keras` et les classes enregistrées dans `models/classes.npy`.

Pour lancer la démonstration :

```bash
python src/demo.py
```

Placer la main dans le carré vert affiché à l'écran.

Appuyer sur la touche `q` pour quitter la démonstration.

## 8. Modèle CNN

Le projet utilise un réseau de neurones convolutif (CNN) pour apprendre à reconnaître les différentes configurations de la main.

Le modèle entraîné est enregistré au format `.keras` dans le dossier `models/`.

## 9. Résultat attendu

Le système doit permettre de :
- Capturer les signes de la main avec une webcam.
- Identifier la lettre correspondante.
- Afficher la prédiction en temps réel.
- Afficher le niveau de confiance de la prédiction.

La qualité de la reconnaissance dépend notamment de la position de la main, de l'éclairage et des conditions de capture.

## 10. Auteurs

Projet académique réalisé dans le cadre d'un travail en intelligence artificielle et innovation.

**Thème :** Reconnaissance de l'alphabet de la langue des signes américaine à l'aide d'un réseau de neurones convolutif (CNN).

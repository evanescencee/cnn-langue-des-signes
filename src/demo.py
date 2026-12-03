# Démo en temps réel : reconnaissance de l'alphabet ASL avec la webcam
# Placez votre main dans le carré vert ; la lettre reconnue s'affiche à l'écran.
import cv2
import numpy as np
from collections import deque
from tensorflow import keras

CHEMIN_MODELE = "models/modele_final_perso3.keras"
CHEMIN_CLASSES = "models/classes.npy"
TAILLE = 64                 # taille d'image attendue par le modèle
COTE_CARRE = 300            # taille du carré vert (en pixels)
SEUIL_CONFIANCE = 0.50      # en dessous, on affiche "?"
NB_IMAGES_LISSAGE = 10      # nombre d'images utilisées pour lisser les probabilités
NB_IMAGES_CHANGEMENT = 8    # images consécutives nécessaires avant de changer de lettre

# Chargement du modèle et de la liste des lettres
modele = keras.models.load_model(CHEMIN_MODELE)
classes = np.load(CHEMIN_CLASSES)

camera = cv2.VideoCapture(0)
if not camera.isOpened():
    raise SystemExit("Impossible d'ouvrir la webcam.")

historique = deque(maxlen=NB_IMAGES_LISSAGE)   # dernières probabilités
lettre_affichee = "?"
candidate_precedente = "?"
compteur_changement = 0

while True:
    ok, image = camera.read()
    if not ok:
        break

    hauteur, largeur = image.shape[:2]
    # Position du carré vert : à droite, centré verticalement
    x1 = largeur - COTE_CARRE - 40
    y1 = (hauteur - COTE_CARRE) // 2
    x2, y2 = x1 + COTE_CARRE, y1 + COTE_CARRE

    # Découpe de la zone, conversion BGR -> RGB (comme à l'entraînement), redimensionnement
    zone = image[y1:y2, x1:x2]
    zone = cv2.cvtColor(zone, cv2.COLOR_BGR2RGB)
    zone = cv2.resize(zone, (TAILLE, TAILLE))
    entree = np.expand_dims(zone.astype("float32"), axis=0)   # le modèle normalise lui-même

        # Prédiction : probabilité pour chaque lettre, moyennée sur les dernières images
    probas = modele(entree, training=False).numpy()[0]
    historique.append(probas)
    moyenne = np.mean(historique, axis=0)
    indice = int(np.argmax(moyenne))
    confiance = float(moyenne[indice])
    candidate = classes[indice] if confiance >= SEUIL_CONFIANCE else "?"

        # Affichage des 3 meilleures hypothèses (utile pour comprendre les confusions)
    top3 = np.argsort(moyenne)[::-1][:3]
    texte_top3 = " | ".join(f"{classes[i]} {moyenne[i]:.0%}" for i in top3)
    cv2.putText(image, texte_top3, (20, 130),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    # La lettre affichée ne change que si la nouvelle lettre revient plusieurs fois de suite
    if candidate == lettre_affichee:
        compteur_changement = 0
    elif candidate == candidate_precedente:
        compteur_changement += 1
    else:
        compteur_changement = 1
    candidate_precedente = candidate
    if compteur_changement >= NB_IMAGES_CHANGEMENT:
        lettre_affichee = candidate
        compteur_changement = 0
    lettre = lettre_affichee

    # Affichage
    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(image, f"Lettre : {lettre}", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 0), 3)
    cv2.putText(image, f"Confiance : {confiance:.0%}", (20, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(image, "Appuyez sur q pour quitter", (20, hauteur - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    cv2.imshow("Reconnaissance ASL", image)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
# Démo en temps réel : reconnaissance de l'alphabet ASL avec la webcam
# Placez votre main dans le carré vert ; la lettre reconnue s'affiche à l'écran.
import cv2
import numpy as np
from collections import deque, Counter
from tensorflow import keras

CHEMIN_MODELE = "models/modele_final_perso.keras"
CHEMIN_CLASSES = "models/classes.npy"
TAILLE = 64                 # taille d'image attendue par le modèle
COTE_CARRE = 300            # taille du carré vert (en pixels)
SEUIL_CONFIANCE = 0.70      # en dessous, on affiche "?"
NB_IMAGES_LISSAGE = 7       # nombre d'images utilisées pour stabiliser la lettre

# Chargement du modèle et de la liste des lettres
modele = keras.models.load_model(CHEMIN_MODELE)
classes = np.load(CHEMIN_CLASSES)

camera = cv2.VideoCapture(0)
if not camera.isOpened():
    raise SystemExit("Impossible d'ouvrir la webcam.")

historique = deque(maxlen=NB_IMAGES_LISSAGE)   # dernières prédictions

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

    # Prédiction : probabilité pour chaque lettre
    probas = modele(entree, training=False).numpy()[0]
    indice = int(np.argmax(probas))
    confiance = float(probas[indice])

    historique.append(classes[indice] if confiance >= SEUIL_CONFIANCE else "?")
    lettre = Counter(historique).most_common(1)[0][0]   # vote majoritaire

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
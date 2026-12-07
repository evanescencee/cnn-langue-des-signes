# Collecte d'images personnelles avec la webcam, pour compléter le jeu de données ASL
# Utilisation :
#   - touche d'une lettre (a-z) : choisit la lettre à enregistrer
#   - touche 0 : classe "nothing" (carré vide) ; 1 : "del" ; 2 : "space"
#   - ESPACE : démarre / arrête l'enregistrement
#   - ECHAP : quitter
import os
import cv2

TAILLE = 64
COTE_CARRE = 300            # même taille que dans demo.py
DOSSIER = "data_perso3"      # dossier où seront enregistrées les images
UNE_IMAGE_SUR = 3           # on enregistre une image sur 3 pour varier les poses
SPECIALES = {ord("0"): "nothing", ord("1"): "del", ord("2"): "space"}

camera = cv2.VideoCapture(0)
if not camera.isOpened():
    raise SystemExit("Impossible d'ouvrir la webcam.")

classe = "A"
enregistrement = False
compteur_images = 0

def nombre_fichiers(c):
    dossier = os.path.join(DOSSIER, c)
    return len(os.listdir(dossier)) if os.path.isdir(dossier) else 0

while True:
    ok, image = camera.read()
    if not ok:
        break
    hauteur, largeur = image.shape[:2]
    # Même position du carré que dans demo.py
    x1 = largeur - COTE_CARRE - 40
    y1 = (hauteur - COTE_CARRE) // 2
    x2, y2 = x1 + COTE_CARRE, y1 + COTE_CARRE

    compteur_images += 1
    if enregistrement and compteur_images % UNE_IMAGE_SUR == 0:
        zone = cv2.resize(image[y1:y2, x1:x2], (TAILLE, TAILLE))
        os.makedirs(os.path.join(DOSSIER, classe), exist_ok=True)
        nom = f"{classe}_{nombre_fichiers(classe):04d}.png"
        cv2.imwrite(os.path.join(DOSSIER, classe, nom), zone)

    # Affichage (le carré est rouge pendant l'enregistrement)
    couleur = (0, 0, 255) if enregistrement else (0, 255, 0)
    cv2.rectangle(image, (x1, y1), (x2, y2), couleur, 2)
    etat = "ENREGISTREMENT" if enregistrement else "pause"
    cv2.putText(image, f"Classe : {classe}  ({nombre_fichiers(classe)} images)  [{etat}]",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, couleur, 2)
    cv2.putText(image, "ESPACE : start/stop | ECHAP : quitter",
                (20, hauteur - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    cv2.imshow("Collecte", image)

    touche = cv2.waitKey(1) & 0xFF
    if touche == 27:                      # ECHAP
        break
    elif touche == 32:                    # ESPACE
        enregistrement = not enregistrement
    elif touche in SPECIALES:
        classe, enregistrement = SPECIALES[touche], False
    elif ord("a") <= touche <= ord("z"):
        classe, enregistrement = chr(touche).upper(), False

camera.release()
cv2.destroyAllWindows()
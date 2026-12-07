
# Prétraitement des images ASL

import cv2
import numpy as np

from sklearn.model_selection import train_test_split


# 1. Redimensionner et normaliser une image

def pretraiter_image(image):
    """
    Redimensionne une image en 64x64 et normalise ses pixels.
    """

    image = cv2.resize(image, (64, 64))

    image = image.astype("float32") / 255.0

    return image


# 2. Préparer les données pour le CNN

def preparer_donnees(images, labels):
    """
    Prétraite les images et sépare les données en
    ensembles d'entraînement, de validation et de test.
    """

    # Prétraitement des images
    images = np.array(
        [pretraiter_image(image) for image in images],
        dtype=np.float32
    )

    labels = np.array(labels)

    # Séparation : 70% entraînement et 30% temporaire
    X_train, X_temp, y_train, y_temp = train_test_split(
        images,
        labels,
        test_size=0.30,
        random_state=42,
        stratify=labels
    )

    # Séparation du temporaire : 15% validation et 15% test
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=42,
        stratify=y_temp
    )

    return X_train, X_val, X_test, y_train, y_val, y_test

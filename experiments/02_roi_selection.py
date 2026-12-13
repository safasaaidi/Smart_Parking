
import cv2
from matplotlib.pyplot import gray
import numpy as np


# ==================================================
# 1. CHARGEMENT DE L'IMAGE
# ==================================================

IMAGE_PATH = "data/raw/parking_test.png"

image = cv2.imread(IMAGE_PATH)

if image is None:
    print("Erreur : image introuvable")
    exit()

print("Dimensions :", image.shape)


# ==================================================
# 2. PREPARATION DE LA SELECTION
# ==================================================

# Liste qui va contenir les coordonnees des quatre points
points = []

# Copie de l'image pour dessiner sans modifier l'originale
selection = image.copy()


# ==================================================
# 3. RECUPERATION DES POINTS AVEC LA SOURIS
# ==================================================

def select_space(event, x, y, flags, param):

    # Verifier si l'utilisateur a fait un clic gauche
    if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:

        # Ajouter les coordonnees dans la liste
        points.append((x, y))

        print("Point", len(points), ":", (x, y))

        # Dessiner un cercle sur le point selectionne
        cv2.circle(selection, (x, y), 6, (0, 0, 255), -1)

        # Relier les points successifs
        if len(points) > 1:
            cv2.line(selection, points[-2], points[-1], (0, 255, 0), 2)

        # Verifier si les quatre points sont selectionnes
        if len(points) == 4:

            polygon = np.array(points, dtype=np.int32)

            # Fermer le polygone
            cv2.polylines(selection, [polygon], True, (0, 255, 0), 2)

            print("Coordonnees du polygone :", points)

                # Creer un masque noir
            mask = np.zeros(image.shape[:2], dtype=np.uint8)

            # Remplir le polygone en blanc
            cv2.fillPoly(mask, [polygon], 255)
            cv2.imshow("Masque binaire", mask)

            # Garder uniquement la zone selectionnee
            roi = cv2.bitwise_and(image, image, mask=mask)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            place_pixels = gray[mask == 255]
            print("Écart-type de la place :", np.std(place_pixels))
            edges = cv2.Canny(gray, 50, 150)
            place_edges = cv2.bitwise_and(edges, edges, mask=mask)
            nombre_contours = np.count_nonzero(place_edges)
            nombre_pixels_place = np.count_nonzero(mask)
            densite = 100 * nombre_contours / nombre_pixels_place

            print(f"Densité de contours : {densite:.2f} %")
            cv2.imshow("Contours de la place", place_edges)
            # Afficher la zone isolee
            cv2.imshow("Zone selectionnee", roi)
            # Actualiser l'affichage
            cv2.imshow("Selection de la place", selection)



# 4. AFFICHAGE ET INTERACTION


window_name = "Selection de la place"

cv2.namedWindow(window_name)
cv2.setMouseCallback(window_name, select_space)

cv2.imshow(window_name, selection)

cv2.waitKey(0)
cv2.destroyAllWindows()


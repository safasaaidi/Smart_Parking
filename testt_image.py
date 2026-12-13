
import cv2
import numpy as np

# 1. CHARGEMENT DE L'IMAGE

image = cv2.imread("data/raw/parking_test.png")

if image is None:
    print("Erreur : image introuvable")
    exit()

print("Dimensions de l'image :", image.shape)


# 2. AFFICHAGE DE L'IMAGE ORIGINALE

cv2.imshow("1 -- Parking original", image)

# 3. RECUPERATION DES COORDONNEES ET PIXELS

def get_pixel(event, x, y, flags, param):

    if event == cv2.EVENT_LBUTTONDOWN:

        pixel = image[y, x]

        print("Coordonnees : X =", x, "| Y =", y)
        print("Valeur du pixel (BGR) :", pixel)


cv2.namedWindow("2 - Recuperation des pixels")
cv2.setMouseCallback("2 - Recuperation des pixels", get_pixel)
cv2.imshow("2 - Recuperation des pixels", image)


# 4. CONVERSION EN NIVEAUX DE GRIS

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

print("Dimensions en niveaux de gris :", gray.shape)

cv2.imshow("3 - Image en niveaux de gris", gray)

#5.comment obtenir le tableau de pixels que presente l'image en niveau de gris

gray_pixel = np.zeros_like(gray)
for i in range(gray.shape[0]):
    for j in range (gray.shape[1]):
        gray_pixel[i,j] = gray[i,j]
print("Type de données :", gray_pixel.dtype)

# Afficher les 10 premières lignes et colonnes
print("Extrait du tableau :")
print(gray_pixel[0:10, 0:10])
np.savetxt("data/outputs/gray_pixels.csv",gray_pixel,fmt="%d",delimiter=",")

print("Les deux matrices sont identiques :",
      np.array_equal(gray, gray_pixel))
# 6. ATTENDRE ET FERMER LES FENETRES

cv2.waitKey(0)
cv2.destroyAllWindows()

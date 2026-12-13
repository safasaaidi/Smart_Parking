import cv2
import numpy as np

video = cv2.VideoCapture("data/raw/parking_mouvements.mp4")

if not video.isOpened():
    raise SystemExit("Impossible d'ouvrir la vidéo.")

images_a_extraire = [
    (2500, "reference_vide"),
    (6000, "seule_rouge_occupee"),
    (9500, "places_occupees"),
    (17000, "places_vides_fin"),
]

for temps_ms, nom in images_a_extraire:
    video.set(cv2.CAP_PROP_POS_MSEC, temps_ms)
    ok, image = video.read()

    if not ok:
        video.release()
        raise SystemExit(f"Impossible de lire l'image à {temps_ms} ms.")

    chemin = f"data/outputs/{nom}.png"
    if not cv2.imwrite(chemin, image):
        video.release()
        raise SystemExit(f"Impossible d'enregistrer {chemin}.")

    print(f"Image enregistrée dans {chemin}")

video.release()

reference = cv2.imread("data/outputs/reference_vide.png", cv2.IMREAD_GRAYSCALE)
mixte = cv2.imread("data/outputs/seule_rouge_occupee.png", cv2.IMREAD_GRAYSCALE)
actuelle = cv2.imread("data/outputs/places_occupees.png", cv2.IMREAD_GRAYSCALE)
vide_fin = cv2.imread("data/outputs/places_vides_fin.png", cv2.IMREAD_GRAYSCALE)

if any(image is None for image in (reference, mixte, actuelle, vide_fin)):
    raise SystemExit("Impossible de relire les quatre images.")

difference_mixte = cv2.absdiff(reference, mixte)
difference_occupee = cv2.absdiff(reference, actuelle)
difference_vide = cv2.absdiff(reference, vide_fin)

places = {
    "Place rouge": [(514, 587), (687, 585), (652, 815), (460, 819)],
    "Place bleue": [(687, 585), (825, 585), (825, 803), (652, 815)],
}

for nom, points in places.items():
    polygon = np.array(points, dtype=np.int32)
    mask = np.zeros_like(reference)
    cv2.fillPoly(mask, [polygon], 255)

    # Utiliser les mêmes pixels pour les deux comparaisons.
    pixels_place = mask == 255
    ecart_mixte = np.mean(difference_mixte[pixels_place])
    ecart_occupe = np.mean(difference_occupee[pixels_place])
    ecart_vide = np.mean(difference_vide[pixels_place])

    print(f"\n{nom}")
    print(f"  Différence à 6 s : {ecart_mixte:.2f}")
    print(f"  Différence avec la voiture : {ecart_occupe:.2f}")
    print(f"  Différence après le départ : {ecart_vide:.2f}")

    difference_place = cv2.bitwise_and(
        difference_occupee, difference_occupee, mask=mask
    )
    cv2.imshow(nom, difference_place)

    _, changements = cv2.threshold(
        difference_place, 20, 255, cv2.THRESH_BINARY
    )
    cv2.imshow(f"Changements - {nom}", changements)

    nom_changements = nom.lower().replace(" ", "_")
    chemin_changements = f"data/outputs/changements_{nom_changements}.png"

    if cv2.imwrite(chemin_changements, changements):
        print(f"Image enregistrée dans {chemin_changements}")
    else:
        print(f"Impossible d'enregistrer {chemin_changements}")
    if cv2.imwrite(chemin, difference_place):
        print(f"  Image enregistrée dans {chemin}")
    else:
        print(f"  Impossible d'enregistrer {chemin}")

cv2.waitKey(0)
cv2.destroyAllWindows()
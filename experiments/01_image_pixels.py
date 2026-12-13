from pathlib import Path

import cv2
import numpy as np


video_path = "data/raw/parking_mouvements.mp4"
dossier_sortie = Path("data/outputs")
dossier_sortie.mkdir(parents=True, exist_ok=True)

seuil_occupation = 10  # Seuil sur l'écart moyen d'une place
seuil_pixel = 20       # Seuil sur l'écart de chaque pixel

images_a_extraire = [
    (2500, "reference_vide"),
    (6000, "seule_rouge_occupee"),
    (9500, "places_occupees"),
    (17000, "places_vides_fin"),
]

video = cv2.VideoCapture(video_path)

if not video.isOpened():
    raise SystemExit("Impossible d'ouvrir la vidéo.")

try:
    for temps_ms, nom in images_a_extraire:
        video.set(cv2.CAP_PROP_POS_MSEC, temps_ms)
        ok, image = video.read()

        if not ok:
            raise SystemExit(f"Impossible de lire l'image à {temps_ms} ms.")

        chemin = dossier_sortie / f"{nom}.png"
        if not cv2.imwrite(str(chemin), image):
            raise SystemExit(f"Impossible d'enregistrer {chemin}.")

        print(f"Image enregistrée dans {chemin}")
finally:
    video.release()


reference = cv2.imread(
    str(dossier_sortie / "reference_vide.png"), cv2.IMREAD_GRAYSCALE
)
mixte = cv2.imread(
    str(dossier_sortie / "seule_rouge_occupee.png"), cv2.IMREAD_GRAYSCALE
)
occupee = cv2.imread(
    str(dossier_sortie / "places_occupees.png"), cv2.IMREAD_GRAYSCALE
)
vide_fin = cv2.imread(
    str(dossier_sortie / "places_vides_fin.png"), cv2.IMREAD_GRAYSCALE
)

if any(image is None for image in (reference, mixte, occupee, vide_fin)):
    raise SystemExit("Impossible de relire les quatre images.")

# Comparer chaque image à la même référence vide.
differences = {
    "6 s": cv2.absdiff(reference, mixte),
    "9,5 s": cv2.absdiff(reference, occupee),
    "17 s": cv2.absdiff(reference, vide_fin),
}

places = {
    "Place rouge": [(514, 587), (687, 585), (652, 815), (460, 819)],
    "Place bleue": [(687, 585), (825, 585), (825, 803), (652, 815)],
}

compteurs = {"6 s": 0, "9,5 s": 0, "17 s": 0}

for nom, points in places.items():
    polygon = np.array(points, dtype=np.int32)
    mask = np.zeros_like(reference)
    cv2.fillPoly(mask, [polygon], 255)
    pixels_place = mask == 255

    print(f"\n{nom}")
    for instant, difference in differences.items():
        ecart_moyen = np.mean(difference[pixels_place])
        print(f"  Différence à {instant} : {ecart_moyen:.2f}")

        if ecart_moyen > seuil_occupation:
            compteurs[instant] += 1

    # Isoler la différence à 9,5 s, quand les deux places sont occupées.
    difference_occupee = differences["9,5 s"]
    difference_place = cv2.bitwise_and(
        difference_occupee, difference_occupee, mask=mask
    )
    cv2.imshow(nom, difference_place)

    # Afficher en blanc les pixels dont l'écart dépasse le seuil.
    _, changements = cv2.threshold(
        difference_place, seuil_pixel, 255, cv2.THRESH_BINARY
    )
    cv2.imshow(f"Changements - {nom}", changements)

    nom_fichier = nom.lower().replace(" ", "_")
    chemin = dossier_sortie / f"difference_{nom_fichier}.png"

    if cv2.imwrite(str(chemin), difference_place):
        print(f"  Image enregistrée dans {chemin}")
    else:
        print(f"  Impossible d'enregistrer {chemin}")

print("\nNombre de places occupées")
for instant, total in compteurs.items():
    print(f"  À {instant} : {total} place(s) occupée(s) sur {len(places)}")

cv2.waitKey(0)
cv2.destroyAllWindows()
import cv2
import numpy as np


if __name__ == "__main__":

    # Création d'une image noire
    img = np.zeros((480, 640, 3), dtype=np.uint8)

    # Coordonnées de la bounding box
    x1, y1 = 150, 100
    x2, y2 = 490, 380

    # Couleurs BGR et police
    green = (0, 255, 0)
    red = (0, 0, 255)
    white = (255, 255, 255)
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Calcul des dimensions
    width = x2 - x1
    height = y2 - y1
    area = width * height

    # Calcul du centre
    center_x = (x1 + x2) // 2
    center_y = (y1 + y2) // 2

    # Dessiner la bounding box
    cv2.rectangle(img, (x1, y1), (x2, y2), green, 2)

    # Afficher le titre
    cv2.putText(img, "RecallVision AI",
                (x1, y1 - 10), font, 0.7, green, 2)

    # Afficher le score de confiance fictif
    cv2.putText(img, "Object detected: 95%",
                (x1 + 10, y1 + 30), font, 0.6, white, 2)

    # Dessiner le centre de la bounding box
    cv2.circle(img, (center_x, center_y), 5, red, -1)

    # Afficher les coordonnées du centre
    cv2.putText(img, f"({center_x}, {center_y})",
                (center_x + 10, center_y),
                font, 0.5, white, 1)

    # Afficher les informations dans le terminal
    print("========== Bounding Box Information ==========")
    print(f"Width  : {width} px")
    print(f"Height : {height} px")
    print(f"Area   : {area} px²")
    print(f"Center : ({center_x}, {center_y})")

    # Affichage de l'image
    cv2.imshow("RecallVision AI", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
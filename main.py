import cv2
import numpy as np
import matplotlib.pyplot as plt
img_bgr = cv2.imread("testtest.jpg")

if img_bgr is None:
    print("Błąd: plik testtest.jpg nie został znaleziony w katalogu.")
    exit()

print("Oryginalny rozmiar:", img_bgr.shape)


img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


plt.figure()
plt.imshow(img_rgb)
plt.title("Oryginalny obraz")
plt.axis("off")
plt.show()
img_resized = cv2.resize(img_bgr, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
print("Rozmiar po zmniejszeniu:", img_resized.shape)


img_gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
print("Rozmiar grayscale:", img_gray.shape)
img_rotated = cv2.rotate(img_gray, cv2.ROTATE_90_CLOCKWISE)
print("Rozmiar po obrocie:", img_rotated.shape)
plt.figure()
plt.imshow(img_rotated, cmap="gray")
plt.title("Obraz wynikowy (zmniejszony, grayscale, obrócony 90°)")
plt.axis("off")
plt.show()


print("Macierz obrazu (tablica wartości pikseli):")
print(img_rotated)

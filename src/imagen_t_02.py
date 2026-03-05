import cv2
import numpy as np
import os
import argparse

#--- CONFIGURACIÓN DE SALIDA ---
OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

#--- CONFIGURACIÓN DE ARGUMENTOS ---
DEFAULT_IMAGE = "data/STScI-01K2JB448ZJPP4WK4JJ7W05EC8.png"

parser = argparse.ArgumentParser(
    description="Detect stellar sources in an astronomical image (Analysis script)."
)
parser.add_argument(
    "-i", "--image",
    default=DEFAULT_IMAGE,
    metavar="PATH",
    help=f"Path to the input image file (default: '{DEFAULT_IMAGE}').",
)
args = parser.parse_args()

#--- FASE 1 — Cargar la Imagen ---
img = cv2.imread(args.image, cv2.IMREAD_UNCHANGED)

if img is None:
    raise ValueError(
        f"Could not load image from path: '{args.image}'.\n"
        "Make sure the file exists and is a valid image."
    )

print("Shape:", img.shape)
print("dtype:", img.dtype)
print("Min:", np.min(img))
print("Max:", np.max(img))
print("Mean:", np.mean(img))
print("Std:", np.std(img))
print("Percentil 1:", np.percentile(img, 1))
print("Percentil 99:", np.percentile(img, 99))

#--- Conversion a escala de grises ---
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

print("Gray Min:", np.min(gray))
print("Gray Max:", np.max(gray))
print("Gray Mean:", np.mean(gray))
print("Gray Std:", np.std(gray))
print("Gray p1:", np.percentile(gray, 1))
print("Gray p99:", np.percentile(gray, 99))

#---03 Analisis separabilidad ---

print("Gray p90:", np.percentile(gray, 90))
print("Gray p95:", np.percentile(gray, 95))
print("Gray p97:", np.percentile(gray, 97))
print("Gray p99:", np.percentile(gray, 99))

total_pixels = gray.size

for t in [180, 200, 220, 230]:
    white_pixels = np.sum(gray >= t)
    ratio = white_pixels / total_pixels
    print(f"Threshold {t} → pixeles blancos: {white_pixels} ({ratio:.4%})")

    #---FASE 4 — Primera Binarización en Imagen Grande ---
    _, binary = cv2.threshold(gray, 220, 255, cv2.THRESH_BINARY)

white_pixels = np.sum(binary == 255)
print("Pixeles blancos:", white_pixels)
print("Porcentaje:", white_pixels / binary.size)

cv2.imwrite(os.path.join(OUTPUT_DIR, "debug_binary_large_220.png"), binary)
print("Imagen binaria guardada.")



# Separar estrellas de nebulosa
#PRUEBA 6A — Aplicar Top-Hat


kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)

cv2.imwrite(os.path.join(OUTPUT_DIR, "debug_tophat.png"), tophat)

print("TopHat generado.")

# PRUEBA 7A — Medir distribución del Top-Hat

print("TopHat Min:", np.min(tophat))
print("TopHat Max:", np.max(tophat))
print("TopHat Mean:", np.mean(tophat))
print("TopHat Std:", np.std(tophat))
print("TopHat p95:", np.percentile(tophat, 95))
print("TopHat p99:", np.percentile(tophat, 99))

#FASE 8 — Primera detección de estrellas
_, stars_binary = cv2.threshold(tophat, 70, 255, cv2.THRESH_BINARY)

white_pixels = np.sum(stars_binary == 255)
print("Pixeles detectados:", white_pixels)
print("Porcentaje:", white_pixels / stars_binary.size)

cv2.imwrite(os.path.join(OUTPUT_DIR, "debug_stars_binary.png"), stars_binary)
print("Imagen binaria de estrellas guardada.")

#FASE 9 — Conteo de estrellas
num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(stars_binary, 8)

print("Componentes detectados (incluyendo fondo):", num_labels)

areas = stats[1:, cv2.CC_STAT_AREA]

print("Cantidad de objetos detectados:", len(areas))
print("Área mínima:", np.min(areas))
print("Área máxima:", np.max(areas))
print("Área media:", np.mean(areas))

print("Percentil 50 (mediana):", np.percentile(areas, 50))
print("Percentil 75:", np.percentile(areas, 75))
print("Percentil 90:", np.percentile(areas, 90))
print("Percentil 95:", np.percentile(areas, 95))
print("Percentil 99:", np.percentile(areas, 99))

#Analizar distribución de áreas

areas = stats[1:, cv2.CC_STAT_AREA]

print("Área mínima:", np.min(areas))
print("Área máxima:", np.max(areas))
print("Área media:", np.mean(areas))

print("Percentil 25:", np.percentile(areas, 25))
print("Percentil 50 (mediana):", np.percentile(areas, 50))
print("Percentil 75:", np.percentile(areas, 75))
print("Percentil 90:", np.percentile(areas, 90))
print("Percentil 95:", np.percentile(areas, 95))
print("Percentil 99:", np.percentile(areas, 99))

#Det Area minima cientifica
print("Area = 1:", np.sum(areas == 1))
print("Area <= 2:", np.sum(areas <= 2))
print("Area <= 3:", np.sum(areas <= 3))
print("Area <= 4:", np.sum(areas <= 4))

#final 
# Crear máscara booleana de componentes válidos
valid_labels = np.where(stats[:, cv2.CC_STAT_AREA] >= 3)[0]

# Excluir fondo si está incluido
valid_labels = valid_labels[valid_labels != 0]

# Crear máscara final
filtered_binary = np.isin(labels, valid_labels).astype(np.uint8) * 255

print("Conteo final (area >= 3):", len(valid_labels))

# Guardar en output/
cv2.imwrite(os.path.join(OUTPUT_DIR, "debug_stars_filtered.png"), filtered_binary)


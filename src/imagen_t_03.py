"""
imagen_t_03.py
==============
Stellar source detection and 3D visualization pipeline for astronomical images.

Usage:
    python imagen_t_03.py                          # uses default image
    python imagen_t_03.py --image path/to/img.png  # any image file
    python imagen_t_03.py -i path/to/img.fits.png  # short flag

This script performs the following steps:
    1. Loads any image supplied via the command line (PNG, JPG, TIFF, etc.).
    2. Applies a Top-Hat morphological filter to isolate point-like stellar sources
       from the diffuse nebula background.
    3. Binarises the result and extracts connected components (stars).
    4. Filters out noise by discarding components with fewer than 3 pixels.
    5. Builds a pandas DataFrame with centroid coordinates and area for each source.
    6. Simulates a depth coordinate (Z axis) inversely proportional to apparent area
       (larger apparent size → closer to observer).
    7. Normalises all spatial coordinates and renders an interactive 3D scatter plot
       using Plotly Express.

Dependencies:
    opencv-python, numpy, pandas, plotly
"""

import argparse
import cv2
import numpy as np
import pandas as pd
import plotly.express as px

import os

# Definir la carpeta de salida
OUTPUT_DIR = "output"

# Crear la carpeta si no existe
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# 0. Command-line argument parsing
# ---------------------------------------------------------------------------

DEFAULT_IMAGE = "data/STScI-01K2JB448ZJPP4WK4JJ7W05EC8.png"

parser = argparse.ArgumentParser(
    description="Detect stellar sources in an astronomical image and render a 3D map."
)
parser.add_argument(
    "-i", "--image",
    default=DEFAULT_IMAGE,
    metavar="PATH",
    help=f"Path to the input image file (default: '{DEFAULT_IMAGE}')."
         " Supports any format readable by OpenCV (PNG, JPG, TIFF, …).",
)
args = parser.parse_args()

# ---------------------------------------------------------------------------
# 1. Image loading
# ---------------------------------------------------------------------------

img = cv2.imread(args.image, cv2.IMREAD_UNCHANGED)

if img is None:
    raise ValueError(
        f"Could not load image from path: '{args.image}'.\n"
        "Make sure the file exists and is a valid image (PNG, JPG, TIFF, …)."
    )

# ---------------------------------------------------------------------------
# 2. Preprocessing
# ---------------------------------------------------------------------------

# Convert the image to grayscale for morphological processing
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Apply a Top-Hat transform to separate point-like stars from the diffuse nebula
# background. An elliptical structuring element of 25×25 pixels is used so that
# extended features (nebula) are suppressed while compact bright spots remain.
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)

# ---------------------------------------------------------------------------
# 3. Star detection via thresholding and connected components
# ---------------------------------------------------------------------------

# Binarise the Top-Hat result to isolate bright stellar sources.
# The threshold value (70) was chosen empirically for this dataset.
_, stars_binary = cv2.threshold(tophat, 70, 255, cv2.THRESH_BINARY)

# Label every connected region in the binary image.
# Connectivity = 8 (diagonal neighbours are considered part of the same component).
num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
    stars_binary, connectivity=8
)

# ---------------------------------------------------------------------------
# 4. Noise filtering
# ---------------------------------------------------------------------------

# Exclude components with an area smaller than 3 pixels to remove isolated noise
# pixels. Label 0 is the background and is always excluded.
valid_labels = np.where(stats[:, cv2.CC_STAT_AREA] >= 3)[0]
valid_labels = valid_labels[valid_labels != 0]  # Remove background label

# Build the final binary mask containing only the validated stellar sources
filtered_binary = np.isin(labels, valid_labels).astype(np.uint8) * 255

print(f"Detected stars: {len(valid_labels)}")

# Save the filtered binary image for visual inspection / debugging
# Combinar la carpeta con el nombre del archivo
debug_path = os.path.join(OUTPUT_DIR, "debug_stars_filtered.png")

# Guardar usando la nueva ruta
cv2.imwrite(debug_path, filtered_binary)


# ---------------------------------------------------------------------------
# 5. Build the stellar source DataFrame (vectorised, no Python loops)
# ---------------------------------------------------------------------------

# Identify indices of components that pass the area filter.
# The stats array starts at index 1 (index 0 = background), so +1 compensates.
valid_mask = stats[1:, cv2.CC_STAT_AREA] >= 3
indices = np.where(valid_mask)[0] + 1

df = pd.DataFrame({
    "id":   indices,
    "x":    centroids[indices, 0],   # Centroid X coordinate (pixels)
    "y":    centroids[indices, 1],   # Centroid Y coordinate (pixels)
    "area": stats[indices, cv2.CC_STAT_AREA],  # Component area (pixels²)
})

# ---------------------------------------------------------------------------
# 6. Simulated depth (Z axis)
# ---------------------------------------------------------------------------

# Stars with a larger apparent area are assumed to be closer to the observer,
# so they receive a smaller Z value. Area is min-max normalised before inversion
# to ensure the Z range spans [0, 1000] across the dataset.
area_norm = (df["area"] - df["area"].min()) / (df["area"].max() - df["area"].min())
df["z"] = (1 - area_norm) * 1000

# Persist the enriched dataset to the 'output' folder
csv_path = os.path.join(OUTPUT_DIR, "stars_data_3d.csv")
df.to_csv(csv_path, index=False)

print(f"Total detected sources: {len(df)}")

# ---------------------------------------------------------------------------
# 7. Coordinate normalisation (Z-score / standard normalisation)
# ---------------------------------------------------------------------------

# Normalise X, Y, and Z to zero mean and unit variance so that the 3D plot
# is not dominated by differences in coordinate scale.
for col in ("x", "y", "z"):
    df[f"{col}_n"] = (df[col] - df[col].mean()) / df[col].std()

# ---------------------------------------------------------------------------
# 8. Interactive 3D visualisation
# ---------------------------------------------------------------------------

fig = px.scatter_3d(
    df,
    x="x_n", y="y_n", z="z_n",
    size="area",   # Marker size proportional to apparent stellar area
    color="area",  # Colour encodes the same quantity for easy identification
    title="3D Simulation of Stellar Sources (JWST)",
    width=900,
    height=900,
)

fig.update_layout(
    scene=dict(
        bgcolor="black",
        xaxis_title="X (normalised)",
        yaxis_title="Y (normalised)",
        zaxis_title="Depth (normalised)",
    )
)

fig.show()
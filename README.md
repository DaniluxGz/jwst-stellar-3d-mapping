# JWST Stellar Source Detection & 3D Spatial Simulation

A computer vision pipeline for detecting **stellar point sources** in images from the **James Webb Space Telescope (JWST)** and generating an **approximate 3D spatial simulation** based on their apparent size.

The project applies classical **image processing and computer vision techniques** to separate stars from diffuse nebula background and visualize detected sources in an interactive 3D environment.

---

# Project Goal

The objective of this project is to explore a reproducible pipeline that can:

* Detect **stellar point sources** in deep space images.
* Separate stars from **diffuse nebula background**.
* Extract **centroid coordinates and morphological properties**.
* Generate a **simulated depth dimension** based on apparent size.
* Visualize the detected sources in **interactive 3D space**.

This project is **experimental and educational** and does **not attempt to reconstruct real astronomical distances**.

---

# Processing Pipeline

The system processes the image through the following stages:

1. **Astronomical image loading**
2. **Grayscale conversion**
3. **Top-Hat morphological filtering**
4. **Threshold segmentation**
5. **Connected components detection**
6. **Noise filtering**
7. **Centroid extraction**
8. **Depth simulation**
9. **Coordinate normalization**
10. **Interactive 3D visualization**

---

# Pipeline Architecture

```
Astronomical Image
        │
        ▼
Grayscale Conversion
        │
        ▼
Top-Hat Morphological Filter
        │
        ▼
Threshold Segmentation
        │
        ▼
Connected Components Detection
        │
        ▼
Noise Filtering
        │
        ▼
Centroid Extraction
        │
        ▼
Depth Simulation (Z-axis)
        │
        ▼
3D Visualization (Plotly)
```

---

# Project Structure

```
jwst-stellar-3d-mapping
│
├── src/
│   └── imagen_t_03.py        # main processing pipeline
│
├── data/                     # place your input image here
│
├── output/                   # generated results
│
├── docs/                     # technical documentation
│
├── requirements.txt
└── .gitignore
```

---

# Installation

Clone the repository:

```
git clone https://github.com/danilx/jwst-stellar-3d-mapping.git
cd jwst-stellar-3d-mapping
```

Create a virtual environment:

```
python -m venv venv
```

Activate the environment:

Windows:

```
venv\Scripts\activate
```

Install dependencies:

```
pip install -r requirements.txt
```

---

# Dataset Requirement

Due to file size limitations, **the dataset is not included in this repository**.

Before running the project, you must place an astronomical image inside the `data/` directory.

Example:

```
data/
   your_image.png
```

You can use any **high-resolution astronomical image**, such as a JWST deep field image.

---

# Usage

Run the pipeline:

```
python src/imagen_t_03.py
```

Or specify a custom image:

```
python src/imagen_t_03.py --image data/your_image.png
```

---

# Generated Outputs

The system produces the following outputs:

### Processed dataset

```
stars_data_3d.csv
```

Columns:

| Column      | Description                 |
| ----------- | --------------------------- |
| id          | detected source ID          |
| x,y         | centroid coordinates        |
| area        | apparent area of the source |
| z           | simulated depth             |
| x_n,y_n,z_n | normalized coordinates      |

---

### Debug image

```
debug_stars_filtered.png
```

This image shows the detected stellar sources after noise filtering.

---

# 3D Visualization

The pipeline generates an **interactive 3D scatter plot** using Plotly where:

* Marker **size** represents apparent stellar area
* Marker **color** represents the same value
* The **Z axis** represents simulated depth

Depth is computed using:

```
z = (1 - area_normalized) * 1000
```

Assumption:

* larger apparent sources → closer
* smaller sources → farther away

This is a **visual simulation only**, not a physical distance measurement.

---

# Dependencies

* OpenCV
* NumPy
* Pandas
* Plotly

Install them using:

```
pip install -r requirements.txt
```

---

# Limitations

This model has several simplifications:

* The depth dimension is **simulated**, not physical.
* No **spectroscopic or parallax data** is used.
* Threshold selection is **empirical**.
* The system is intended for **visual exploration and experimentation**.

---

# Possible Improvements

Future enhancements may include:

* Adaptive thresholding (Otsu / adaptive threshold)
* Stellar **PSF fitting**
* Photometric brightness estimation
* Spatial clustering of sources
* Realistic 3D reconstruction techniques
* Integration with **FITS astronomical data**

---

# Author
Danilo Gonzalez - Software Developer  
Experimental project exploring astronomical image analysis using Python and computer vision techniques.

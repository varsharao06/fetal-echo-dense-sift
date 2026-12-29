"""Local adaptation of the fetal echocardiogram feature notebook."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler


def preprocess(raw):
    """Resize and enhance one grayscale image. This is not de-identification."""
    if raw is None or raw.ndim != 2 or raw.dtype != np.uint8 or not raw.size:
        raise ValueError("Expected a nonempty grayscale uint8 image")
    img = cv2.resize(raw, (256, 256))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (4, 4))
    bright = cv2.morphologyEx(img, cv2.MORPH_TOPHAT, kernel)
    _, mask = cv2.threshold(bright, 40, 255, cv2.THRESH_BINARY)
    outlines, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    small = np.zeros_like(img)
    for c in outlines:
        if 5 < cv2.contourArea(c) < 180:
            cv2.drawContours(small, [c], -1, 255, thickness=cv2.FILLED)
    cleaned = cv2.inpaint(img, small, 2, cv2.INPAINT_TELEA)
    denoised = cv2.fastNlMeansDenoising(
        cleaned, h=3, templateWindowSize=7, searchWindowSize=21
    )
    sharp = cv2.filter2D(denoised, -1, np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]]))
    return cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(sharp)


def grid():
    return [
        cv2.KeyPoint(float(x), float(y), 8)
        for y in range(0, 256, 8)
        for x in range(0, 256, 8)
    ]


def describe(image):
    _, desc = cv2.SIFT_create().compute(preprocess(image), grid())
    if desc is None or desc.shape != (1024, 128):
        raise ValueError("Unexpected SIFT output")
    return desc


def histogram(indices):
    if not len(indices) or np.min(indices) < 0 or np.max(indices) >= 16:
        raise ValueError("Expected visual word IDs between 0 and 15")
    return np.bincount(indices, minlength=16) / len(indices)


def fit_features(images):
    """Fit the original descriptive pipeline to one collection, in memory."""
    blocks = [describe(image) for image in images]
    if len(blocks) < 6:
        raise ValueError("Six PCA components require at least six images")
    stacked = np.vstack(blocks)
    vocab = KMeans(n_clusters=16, random_state=42, n_init=10).fit(stacked)
    if np.unique(vocab.labels_).size < 16:
        raise ValueError("Insufficient descriptor diversity")
    hist = np.array([histogram(vocab.predict(b)) for b in blocks])
    if not np.any(hist.var(axis=0) > 0):
        raise ValueError("No variation in histograms")
    pca = PCA(n_components=6, random_state=42)
    projected = pca.fit_transform(hist)
    angles = MinMaxScaler(feature_range=(0, np.pi)).fit_transform(projected)
    return angles, {
        "images": len(blocks),
        "total_descriptors": len(stacked),
        "histograms": list(hist.shape),
        "features": list(angles.shape),
        "retained_percent": round(float(pca.explained_variance_ratio_.sum()) * 100, 2),
    }


def read_images(folder):
    if not folder.is_dir():
        raise ValueError("Expected a local directory")
    valid = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    paths = sorted(
        p
        for p in folder.rglob("*")
        if p.suffix.lower() in valid and p.is_file() and not p.is_symlink()
    )
    if not paths:
        raise ValueError("No supported images")
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError("Unreadable input image")
        yield image


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Report feature dimensions and PCA variance only"
    )
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    cv2.setLogLevel(0)
    try:
        _, summary = fit_features(read_images(args.folder))
    except (ValueError, OSError, cv2.error):
        parser.exit(
            1,
            "Could not process the collection. Check format, access, count and image diversity.\n",
        )
    print(json.dumps(summary, indent=2))

import cv2
import numpy as np


def compute_luminance_stats(gray: np.ndarray) -> dict:
    """Calcule la luminance moyenne, le contraste (ecart-type) et l'histogramme."""
    if gray is None or gray.size == 0:
        raise ValueError("Image en niveaux de gris vide.")

    mean_luma = float(np.mean(gray))
    contrast_std = float(np.std(gray))
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
    hist_norm = hist / (float(np.sum(hist)) + 1e-9)

    return {
        "mean_luminance": round(mean_luma, 2),
        "contrast_std": round(contrast_std, 2),
        "histogram": hist,
        "histogram_norm": hist_norm,
    }


def preprocess_frame(
    frame_bgr: np.ndarray,
    blur_type: str = "gaussian",
    ksize: int = 5,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Convertit l'image en niveaux de gris, calcule les statistiques de luminance/contraste
    et applique un filtrage ('gaussian' ou 'median') justifie par le bruit du capteur/compression.
    """
    if frame_bgr is None or frame_bgr.size == 0:
        raise ValueError("Frame BGR vide.")

    # Force une taille de noyau impaire >= 3
    k = int(ksize)
    if k < 3:
        k = 3
    if k % 2 == 0:
        k += 1

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    stats = compute_luminance_stats(gray)

    mode = blur_type.lower().strip()
    if mode == "gaussian":
        # Lissage gaussien : preserve mieux les transitions progressives et reduit le bruit haute frequence
        blurred = cv2.GaussianBlur(gray, (k, k), sigmaX=0)
    elif mode == "median":
        # Filtre median : non lineaire, efficace contre les bruits impulsionnels et artefacts de compression
        blurred = cv2.medianBlur(gray, k)
    else:
        raise ValueError(f"Type de filtre non supporte : '{blur_type}'. Utilisez 'gaussian' ou 'median'.")

    stats["filter_used"] = mode
    stats["kernel_size"] = k
    return gray, blurred, stats
from collections import Counter, deque
import cv2
import numpy as np


def classify_traffic_light_frame(
    frame_bgr: np.ndarray,
    roi_cfg: dict,
    min_ratio: float = 0.04,
    fallback_pad_px: int = 12,
) -> tuple[str, dict]:
    """
    Analyse du feu tricolore :
    1) Garde la ROI complete pour l'affichage.
    2) Applique un rognage interne (inner crop) pour exclure le boitier jaune externe.
    3) Divise la zone en 3 tiers (haut=RED, milieu=YELLOW, bas=GREEN) et combine HSV + luminance.
    """
    h_img, w_img = frame_bgr.shape[:2]
    x1 = int(roi_cfg["x1"])
    y1 = int(roi_cfg["y1"])
    x2 = int(roi_cfg["x2"])
    y2 = int(roi_cfg["y2"])

    if (x2 - x1) < 4:
        x1 -= fallback_pad_px
        x2 += fallback_pad_px
    if (y2 - y1) < 4:
        y1 -= fallback_pad_px
        y2 += fallback_pad_px

    x1 = max(0, min(w_img - 1, x1))
    x2 = max(x1 + 1, min(w_img, x2))
    y1 = max(0, min(h_img - 1, y1))
    y2 = max(y1 + 1, min(h_img, y2))

    # Boite complete pour l'affichage visuel propre
    display_roi = [x1, y1, x2, y2]

    crop = frame_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return "UNKNOWN", {"red": 0.0, "yellow": 0.0, "green": 0.0, "roi": display_roi}

    # Rognage interne pour eliminer la bordure jaune du boitier (22% de chaque cote)
    ch, cw = crop.shape[:2]
    mx = max(1, int(cw * 0.22)) if cw > 10 else 0
    my = max(1, int(ch * 0.08)) if ch > 16 else 0
    inner = crop[my : max(my + 1, ch - my), mx : max(mx + 1, cw - mx)]

    hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
    ih = inner.shape[0]
    if ih < 6:
        return "UNKNOWN", {"red": 0.0, "yellow": 0.0, "green": 0.0, "roi": display_roi}

    # Decoupage spatial des 3 ampoules (haut, milieu, bas)
    t1 = ih // 3
    t2 = (2 * ih) // 3
    top = hsv[:t1, :]
    mid = hsv[t1:t2, :]
    bot = hsv[t2:, :]

    # Score couleur + intensite lumineuse (les ampoules allumees ont V eleve)
    red_m1 = cv2.inRange(top, np.array([0, 70, 80]), np.array([10, 255, 255]))
    red_m2 = cv2.inRange(top, np.array([170, 70, 80]), np.array([179, 255, 255]))
    red_ratio = float(np.count_nonzero(cv2.bitwise_or(red_m1, red_m2))) / float(top.size / 3 + 1e-6)

    yellow_m = cv2.inRange(mid, np.array([11, 80, 110]), np.array([30, 255, 255]))
    yellow_ratio = float(np.count_nonzero(yellow_m)) / float(mid.size / 3 + 1e-6)

    green_m = cv2.inRange(bot, np.array([35, 60, 80]), np.array([95, 255, 255]))
    green_ratio = float(np.count_nonzero(green_m)) / float(bot.size / 3 + 1e-6)

    ratios = {
        "red": round(red_ratio, 4),
        "yellow": round(yellow_ratio, 4),
        "green": round(green_ratio, 4),
        "roi": display_roi,
    }

    best_color = max(("red", "yellow", "green"), key=lambda c: ratios[c])
    if ratios[best_color] < min_ratio:
        return "UNKNOWN", ratios

    state_map = {"red": "RED", "yellow": "YELLOW", "green": "GREEN"}
    return state_map[best_color], ratios


class TemporalTrafficLightDetector:
    """Applique un lissage temporel (vote majoritaire sur N frames) sur l'etat du feu."""

    def __init__(self, roi_cfg: dict, window_size: int = 5, min_ratio: float = 0.04):
        self.roi_cfg = roi_cfg
        self.window_size = max(1, int(window_size))
        self.min_ratio = float(min_ratio)
        self.history: deque[str] = deque(maxlen=self.window_size)

    def update(self, frame_bgr: np.ndarray) -> tuple[str, str, dict]:
        """
        Retourne (etat_lisse, etat_brut, details_ratios).
        """
        raw_state, ratios = classify_traffic_light_frame(
            frame_bgr, self.roi_cfg, min_ratio=self.min_ratio
        )
        self.history.append(raw_state)
        smoothed_state = Counter(self.history).most_common(1)[0][0]
        return smoothed_state, raw_state, ratios
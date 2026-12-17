import math
import cv2
import numpy as np


class SimpleCentroidTracker:
    """Associe les detections d'une frame a l'autre par distance euclidienne minimale."""

    def __init__(self, max_distance: float = 80.0, max_disappeared: int = 12):
        self.next_id = 1
        self.objects: dict[int, tuple[int, int]] = {}
        self.disappeared: dict[int, int] = {}
        self.max_distance = max_distance
        self.max_disappeared = max_disappeared

    def update(self, detections: list[tuple[int, int, int, int]]) -> list[dict]:
        """
        detections : liste de bboxes (x1, y1, x2, y2).
        Retourne une liste de {"id": int, "bbox": (x1, y1, x2, y2), "point": (cx, cy_bottom)}.
        """
        if not detections:
            for obj_id in list(self.disappeared.keys()):
                self.disappeared[obj_id] += 1
                if self.disappeared[obj_id] > self.max_disappeared:
                    del self.objects[obj_id]
                    del self.disappeared[obj_id]
            return []

        input_centroids = [((x1 + x2) // 2, y2) for (x1, y1, x2, y2) in detections]

        if not self.objects:
            results = []
            for bbox, c in zip(detections, input_centroids):
                obj_id = self.next_id
                self.next_id += 1
                self.objects[obj_id] = c
                self.disappeared[obj_id] = 0
                results.append({"id": obj_id, "bbox": bbox, "point": c})
            return results

        obj_ids = list(self.objects.keys())
        obj_centroids = list(self.objects.values())

        used_rows = set()
        used_cols = set()
        assignments = {}

        # Paires (distance, row_idx, col_idx)
        pairs = []
        for r, oc in enumerate(obj_centroids):
            for c_idx, ic in enumerate(input_centroids):
                dist = math.hypot(oc[0] - ic[0], oc[1] - ic[1])
                pairs.append((dist, r, c_idx))
        pairs.sort(key=lambda x: x[0])

        for dist, r, c_idx in pairs:
            if dist > self.max_distance:
                break
            if r in used_rows or c_idx in used_cols:
                continue
            obj_id = obj_ids[r]
            self.objects[obj_id] = input_centroids[c_idx]
            self.disappeared[obj_id] = 0
            assignments[c_idx] = obj_id
            used_rows.add(r)
            used_cols.add(c_idx)

        for r, obj_id in enumerate(obj_ids):
            if r not in used_rows:
                self.disappeared[obj_id] += 1
                if self.disappeared[obj_id] > self.max_disappeared:
                    del self.objects[obj_id]
                    del self.disappeared[obj_id]

        results = []
        for c_idx, (bbox, c) in enumerate(zip(detections, input_centroids)):
            if c_idx in assignments:
                obj_id = assignments[c_idx]
            else:
                obj_id = self.next_id
                self.next_id += 1
                self.objects[obj_id] = c
                self.disappeared[obj_id] = 0
            results.append({"id": obj_id, "bbox": bbox, "point": c})

        return results


class ClassicVehicleTracker:
    """
    Pipeline classique : MOG2 + ouverture/fermeture morphologique +
    filtrage geometrique (aire, ratio) + suivi par centroide.
    """

    def __init__(self, min_area: int = 1200, max_area: int = 80000):
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=300, varThreshold=40, detectShadows=True
        )
        self.kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        self.min_area = min_area
        self.max_area = max_area
        self.tracker = SimpleCentroidTracker(max_distance=90.0, max_disappeared=10)

    def detect_and_track(self, blurred_gray: np.ndarray) -> tuple[list[dict], np.ndarray]:
        fg_mask = self.bg_subtractor.apply(blurred_gray)
        # Supprimer les ombres detectees par MOG2 (valeur 127)
        _, clean_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
        clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_OPEN, self.kernel_open)
        clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_CLOSE, self.kernel_close)

        contours, _ = cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        bboxes = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_area or area > self.max_area:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            aspect_ratio = w / float(h + 1e-5)
            if 0.4 <= aspect_ratio <= 4.0:
                bboxes.append((x, y, x + w, y + h))

        tracked = self.tracker.update(bboxes)
        return tracked, clean_mask
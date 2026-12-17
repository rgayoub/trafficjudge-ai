from collections import defaultdict, deque
import json
import os
import cv2
from ultralytics import YOLO

VIDEO_IN = os.path.join("data", "raw", "rlr_occasions.mp4")
CONFIG_PATH = os.path.join("data", "config_rois.json")
VIDEO_OUT_AI = os.path.join("outputs", "demo_ai_annotated.mp4")
VIDEO_OUT_CLASSIC = os.path.join("outputs", "demo_classic_annotated.mp4")

MAX_SECONDS = 30  # Limite à 30 secondes pour aller vite
TRAIL_LENGTH = 30  # Nombre de points conservés pour la trace jaune


def load_rois():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    stop = cfg.get("stop_line", {})
    pt_a = tuple(map(int, stop["A"])) if "A" in stop else (93, 397)
    pt_b = tuple(map(int, stop["B"])) if "B" in stop else (1186, 467)

    tl = cfg.get("traffic_light_roi", {})
    tl_coords = (
        (int(tl["x1"]), int(tl["y1"]), int(tl["x2"]), int(tl["y2"]))
        if all(k in tl for k in ("x1", "y1", "x2", "y2"))
        else (887, 42, 921, 97)
    )
    return pt_a, pt_b, tl_coords


def main():
    os.makedirs("outputs", exist_ok=True)
    pt_a, pt_b, tl_coords = load_rois()

    cap = cv2.VideoCapture(VIDEO_IN)
    if not cap.isOpened():
        raise FileNotFoundError(f"Impossible d'ouvrir {VIDEO_IN}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    max_frames = int(fps * MAX_SECONDS)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_ai = cv2.VideoWriter(VIDEO_OUT_AI, fourcc, fps, (w, h))
    out_classic = cv2.VideoWriter(VIDEO_OUT_CLASSIC, fourcc, fps, (w, h))

    # Modèle IA + historique de trajectoire
    model = YOLO("yolov8n.pt")
    vehicle_classes = [2, 3, 5, 7]  # car, motorcycle, bus, truck
    track_history = defaultdict(lambda: deque(maxlen=TRAIL_LENGTH))

    # Modèle Classique (MOG2)
    fgbg = cv2.createBackgroundSubtractorMOG2(
        history=500, varThreshold=50, detectShadows=True
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    print(
        f"Démarrage : traitement de {max_frames} images "
        f"({MAX_SECONDS}s max à {fps:.1f} FPS)..."
    )

    frame_idx = 0
    while frame_idx < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        t_sec = frame_idx / fps

        if frame_idx % 50 == 0 or frame_idx == 1:
            print(f"Frame {frame_idx}/{max_frames} ({t_sec:.1f}s / {MAX_SECONDS}s)...")

        # --- 1. Vidéo IA (YOLOv8n + ByteTrack + Trajectoire) ---
        frame_ai = frame.copy()
        cv2.line(frame_ai, pt_a, pt_b, (0, 0, 255), 3)
        cv2.rectangle(
            frame_ai,
            (tl_coords[0], tl_coords[1]),
            (tl_coords[2], tl_coords[3]),
            (0, 0, 255),
            2,
        )

        results = model.track(frame_ai, persist=True, classes=vehicle_classes, verbose=False)
        if results and results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            ids = results[0].boxes.id.int().cpu().numpy()
            for box, tid in zip(boxes, ids):
                x1, y1, x2, y2 = map(int, box)
                cx, cy = (x1 + x2) // 2, y2

                # Enregistrer la position pour la trace
                track_history[tid].append((cx, cy))
                pts = list(track_history[tid])
                for i in range(1, len(pts)):
                    cv2.line(frame_ai, pts[i - 1], pts[i], (0, 255, 255), 2)

                # Boîte, point de contact et ID
                cv2.rectangle(frame_ai, (x1, y1), (x2, y2), (16, 185, 129), 2)
                cv2.circle(frame_ai, (cx, cy), 5, (0, 255, 255), -1)
                cv2.putText(
                    frame_ai,
                    f"ID {tid}",
                    (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (16, 185, 129),
                    2,
                )

        cv2.putText(
            frame_ai,
            f"TrafficJudge AI | t={t_sec:.2f}s | YOLOv8n + ByteTrack",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2,
        )
        out_ai.write(frame_ai)

        # --- 2. Vidéo Classique (MOG2) ---
        frame_cl = frame.copy()
        fg_mask = fgbg.apply(frame_cl)
        _, fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)

        cv2.line(frame_cl, pt_a, pt_b, (0, 0, 255), 3)
        cv2.rectangle(
            frame_cl,
            (tl_coords[0], tl_coords[1]),
            (tl_coords[2], tl_coords[3]),
            (0, 0, 255),
            2,
        )
        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            if cv2.contourArea(cnt) < 800:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            cx, cy = x + bw // 2, y + bh
            cv2.rectangle(frame_cl, (x, y), (x + bw, y + bh), (255, 165, 0), 2)
            cv2.circle(frame_cl, (cx, cy), 5, (0, 255, 255), -1)

        cv2.putText(
            frame_cl,
            f"TrafficJudge Classic | t={t_sec:.2f}s | MOG2",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2,
        )
        out_classic.write(frame_cl)

    cap.release()
    out_ai.release()
    out_classic.release()
    print(f"Terminé ! Vidéo IA générée : {VIDEO_OUT_AI}")
    print(f"Terminé ! Vidéo Classique générée : {VIDEO_OUT_CLASSIC}")


if __name__ == "__main__":
    main()
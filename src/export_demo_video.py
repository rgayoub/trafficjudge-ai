from collections import defaultdict, deque
import json
import os
import cv2
from math import dist
from traffic_light import TemporalTrafficLightDetector
from judge_engine import signed_side

VIDEO_IN = os.path.join("data", "raw", "rlr_occasions.mp4")
CONFIG_PATH = os.path.join("data", "config_rois.json")
VIDEO_OUT_AI = os.path.join("outputs", "demo_ai_annotated.mp4")
VIDEO_OUT_CLASSIC = os.path.join("outputs", "demo_classic_annotated.mp4")

MAX_SECONDS = 30  # Limite à 30 secondes pour aller vite
TRAIL_LENGTH = 30  # Nombre de points conservés pour la trace jaune


def load_rois():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    cfg = cfg.get(os.path.basename(VIDEO_IN), cfg)

    stop = cfg.get("stop_line", {})
    pt_a = tuple(map(int, stop["A"])) if "A" in stop else (93, 397)
    pt_b = tuple(map(int, stop["B"])) if "B" in stop else (1186, 467)

    tl = cfg.get("traffic_light_roi", {})
    tl_coords = (
        (int(tl["x1"]), int(tl["y1"]), int(tl["x2"]), int(tl["y2"]))
        if all(k in tl for k in ("x1", "y1", "x2", "y2"))
        else (887, 42, 921, 97)
    )
    return pt_a, pt_b, tl_coords, float(cfg.get("start_time_s", 4))


BLACK, WHITE = (0, 0, 0), (255, 255, 255)
GREEN, YELLOW, RED = (0, 230, 0), (0, 255, 255), (0, 0, 230)
COLORS = {"moving": (GREEN, BLACK), "stopped": (YELLOW, BLACK),
          "VIOLATION": (RED, WHITE)}
FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_label_badge(frame, x, y, text, bg, fg):
    width = frame.shape[1]
    scale = min(0.55, (width - 14) / cv2.getTextSize(text, FONT, 1, 1)[0][0])
    (tw, th), base = cv2.getTextSize(text, FONT, scale, 1)
    bw, bh = tw + 12, th + base + 8
    left = max(0, min(x, width - bw))
    top = y - bh if y - bh >= 40 else max(40, y)
    top = min(top, frame.shape[0] - bh)
    cv2.rectangle(frame, (left, top), (left + bw - 1, top + bh - 1), bg, -1)
    cv2.putText(frame, text, (left + 6, top + th + 4), FONT, scale, fg, 1, cv2.LINE_AA)


def banner(frame, text):
    scale = min(0.75, (frame.shape[1] - 28) / cv2.getTextSize(text, FONT, 1, 2)[0][0])
    cv2.rectangle(frame, (0, 0), (frame.shape[1]-1, 39), (24, 22, 18), -1)
    cv2.putText(frame, text, (12, 28), FONT, scale, WHITE, 2, cv2.LINE_AA)


def vehicle_status(pts, a, b, light_state):
    if len(pts) >= 2 and light_state == "RED":
        p, q = pts[-2:]
        # Même convention que JudgeEngine, limitée au segment A-B.
        if (signed_side(p, a, b) != 0
                and signed_side(p, a, b) * signed_side(q, a, b) <= 0
                and signed_side(a, p, q) * signed_side(b, p, q) <= 0):
            return "VIOLATION"
    if len(pts) >= 5 and sum(map(dist, pts[-5:-1], pts[-4:])) < 4:
        return "stopped"
    return "moving"


def main():
    from ultralytics import YOLO

    os.makedirs("outputs", exist_ok=True)
    pt_a, pt_b, tl_coords, start = load_rois()

    cap = cv2.VideoCapture(VIDEO_IN)
    if not cap.isOpened():
        raise FileNotFoundError(f"Impossible d'ouvrir {VIDEO_IN}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    max_frames = int(fps * MAX_SECONDS)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_ai = cv2.VideoWriter(VIDEO_OUT_AI, fourcc, fps, (w, h))
    out_classic = cv2.VideoWriter(VIDEO_OUT_CLASSIC, fourcc, fps, (w, h))

    if not out_ai.isOpened() or not out_classic.isOpened():
        raise RuntimeError("Impossible de créer les fichiers MP4")
    light = TemporalTrafficLightDetector(dict(zip(("x1","y1","x2","y2"), tl_coords)))
    violated_ids = set()
    last_seen = {}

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
        t_sec = start + (frame_idx - 1) / fps

        if frame_idx % 50 == 0 or frame_idx == 1:
            print(f"Frame {frame_idx}/{max_frames} (source {t_sec:.2f}s)...")

        # --- 1. Vidéo IA (YOLOv8n + ByteTrack + Trajectoire) ---
        light_state, _, _ = light.update(frame)
        light_color = {"RED": RED, "GREEN": GREEN, "YELLOW": YELLOW}.get(light_state, WHITE)
        badges = []
        frame_ai = frame.copy()
        cv2.line(frame_ai, pt_a, pt_b, (0, 0, 255), 3)
        cv2.rectangle(
            frame_ai,
            (tl_coords[0], tl_coords[1]),
            (tl_coords[2], tl_coords[3]),
            light_color,
            2,
        )

        results = model.track(frame, tracker="bytetrack.yaml", persist=True, conf=0.35, device="cpu", classes=vehicle_classes, verbose=False)
        if results and results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            ids = results[0].boxes.id.int().cpu().numpy()
            for box, tid in zip(boxes, ids):
                x1, y1, x2, y2 = map(int, box)
                cx, cy = (x1 + x2) // 2, y2

                if last_seen.get(tid) != frame_idx - 1:
                    track_history[tid].clear()
                last_seen[tid] = frame_idx
                track_history[tid].append((cx, cy))
                pts = list(track_history[tid])
                for i in range(1, len(pts)):
                    cv2.line(frame_ai, pts[i - 1], pts[i], (0, 255, 255), 2)

                status = vehicle_status(pts, pt_a, pt_b, light_state)
                if status == "VIOLATION":
                    violated_ids.add(tid)
                if tid in violated_ids:
                    status = "VIOLATION"
                bg, fg = COLORS[status]
                cv2.rectangle(frame_ai, (x1, y1), (x2, y2), bg, 2)
                cv2.circle(frame_ai, (cx, cy), 5, YELLOW, -1)
                badges.append((x1, y1, f"ID {tid} | {status}", bg, fg))

        for badge in badges:
            draw_label_badge(frame_ai, *badge)
        banner(frame_ai, f"TrafficJudge AI | t={t_sec:.2f}s | YOLOv8n + ByteTrack")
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
            light_color,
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

        banner(frame_cl, f"TrafficJudge Classic | t={t_sec:.2f}s | MOG2")
        out_classic.write(frame_cl)

    cap.release()
    out_ai.release()
    out_classic.release()
    if frame_idx != max_frames:
        raise RuntimeError(f"Vidéo incomplète : {frame_idx}/{max_frames}")
    print(f"Terminé ! Vidéo IA générée : {VIDEO_OUT_AI}")
    print(f"Terminé ! Vidéo Classique générée : {VIDEO_OUT_CLASSIC}")


if __name__ == "__main__":
    main()

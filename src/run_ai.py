import csv
import json
import os
import time
import cv2
from ultralytics import YOLO

from judge_engine import ViolationJudgeEngine
from traffic_light import TemporalTrafficLightDetector

VIDEO_NAME = "rlr_occasions.mp4"
VIDEO_PATH = os.path.join("data", "raw", VIDEO_NAME)
CONFIG_PATH = os.path.join("data", "config_rois.json")
OUT_CSV = os.path.join("outputs", "ai_events.csv")

# فئات المركبات في COCO dataset: 2=car, 3=motorcycle, 5=bus, 7=truck
VEHICLE_CLASSES = [2, 3, 5, 7]


def main(show_window: bool = True, max_seconds: float = 25.0, model_name: str = "yolov8n.pt"):
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)[VIDEO_NAME]

    start_s = float(cfg.get("start_time_s", 4.0))
    fps_video = float(cfg.get("fps", 30.0))
    stop_line = cfg["stop_line"]
    light_roi = cfg["traffic_light_roi"]

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise FileNotFoundError(f"Impossible d'ouvrir {VIDEO_PATH}")

    cap.set(cv2.CAP_PROP_POS_MSEC, start_s * 1000.0)

    print(f"Chargement du modele {model_name}...")
    model = YOLO(model_name)

    light_det = TemporalTrafficLightDetector(light_roi, window_size=5, min_ratio=0.04)
    judge = ViolationJudgeEngine(
        stop_line_cfg=stop_line,
        video_name=VIDEO_NAME,
        method_name="ai_yolo_bytetrack",
        fps=fps_video,
        save_clips=True,
    )

    a = tuple(map(int, stop_line["A"]))
    b = tuple(map(int, stop_line["B"]))

    frame_count = 0
    t0 = time.perf_counter()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        pos_s = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if pos_s - start_s > max_seconds:
            break

        light_state, _, ratios = light_det.update(frame)

        # تتبع المركبات باستخدام YOLOv8 + ByteTrack
        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=VEHICLE_CLASSES,
            conf=0.35,
            verbose=False,
        )

        tracked_objs = []
        if results and results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            ids = results[0].boxes.id.int().cpu().numpy()
            for box, tid in zip(boxes, ids):
                x1, y1, x2, y2 = map(int, box)
                cx = (x1 + x2) // 2
                cy = y2  # أسفل المربع (موضع العجلات)
                tracked_objs.append({"id": int(tid), "bbox": (x1, y1, x2, y2), "point": (cx, cy)})

        new_events = judge.update(tracked_objs, light_state, pos_s, frame_bgr=frame)
        for ev in new_events:
            print(
                f"[INFRACTION IA] t={ev['timestamp_s']}s | ID={ev['track_id']} | feu={ev['light_state']}"
            )

        frame_count += 1

        if show_window:
            vis = frame.copy()
            cv2.line(vis, a, b, (0, 0, 255), 2)

            rx1, ry1, rx2, ry2 = ratios["roi"]
            light_color = (0, 0, 255) if light_state == "RED" else (0, 255, 255) if light_state == "YELLOW" else (0, 255, 0)
            cv2.rectangle(vis, (rx1, ry1), (rx2, ry2), light_color, 2)

            for obj in tracked_objs:
                x1, y1, x2, y2 = obj["bbox"]
                oid = obj["id"]
                pt = obj["point"]
                box_color = (0, 0, 255) if oid in judge.violated_ids else (0, 255, 0)
                cv2.rectangle(vis, (x1, y1), (x2, y2), box_color, 2)
                cv2.circle(vis, pt, 4, box_color, -1)
                cv2.putText(vis, f"ID {oid}", (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, box_color, 2)

            elapsed = max(1e-6, time.perf_counter() - t0)
            cur_fps = frame_count / elapsed
            hud = f"AI (YOLO+ByteTrack) | t={pos_s:.1f}s | FEU={light_state} | VIOLATIONS={len(judge.events)} | FPS={cur_fps:.1f}"
            cv2.putText(vis, hud, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4)
            cv2.putText(vis, hud, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

            cv2.imshow("TrafficJudge AI - YOLO + ByteTrack", vis)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break

    cap.release()
    if show_window:
        cv2.destroyAllWindows()

    total_time = max(1e-6, time.perf_counter() - t0)
    avg_fps = frame_count / total_time

    os.makedirs("outputs", exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["video", "method", "track_id", "timestamp_s", "light_state", "point", "evidence"],
        )
        writer.writeheader()
        for ev in judge.events:
            writer.writerow(ev)

    print(f"Termine ! Frames={frame_count} | Temps={total_time:.2f}s | FPS moyen={avg_fps:.2f}")
    print(f"Infractions enregistrees : {len(judge.events)} -> {OUT_CSV}")


if __name__ == "__main__":
    main(show_window=True, max_seconds=25.0)
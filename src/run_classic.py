import csv
import json
import os
import time
import cv2

from classic_tracker import ClassicVehicleTracker
from judge_engine import ViolationJudgeEngine
from preprocessing import preprocess_frame
from traffic_light import TemporalTrafficLightDetector

VIDEO_NAME = "rlr_occasions.mp4"
VIDEO_PATH = os.path.join("data", "raw", VIDEO_NAME)
CONFIG_PATH = os.path.join("data", "config_rois.json")
OUT_CSV = os.path.join("outputs", "classic_events.csv")


def main(show_window: bool = True, max_seconds: float = 25.0):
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

    light_det = TemporalTrafficLightDetector(light_roi, window_size=5, min_ratio=0.04)
    tracker = ClassicVehicleTracker(min_area=1200, max_area=80000)
    judge = ViolationJudgeEngine(
        stop_line_cfg=stop_line,
        video_name=VIDEO_NAME,
        method_name="classic",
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

        _, blurred, stats = preprocess_frame(frame, blur_type="gaussian", ksize=5)
        light_state, _, ratios = light_det.update(frame)
        tracked_objs, _ = tracker.detect_and_track(blurred)
        new_events = judge.update(tracked_objs, light_state, pos_s, frame_bgr=frame)

        for ev in new_events:
            print(
                f"[INFRACTION CLASSIQUE] t={ev['timestamp_s']}s | ID={ev['track_id']} | feu={ev['light_state']}"
            )

        frame_count += 1

        if show_window:
            vis = frame.copy()
            # رسم خط التوقف
            cv2.line(vis, a, b, (0, 0, 255), 2)
            # رسم صندوق الإشارة
            rx1, ry1, rx2, ry2 = ratios["roi"]
            light_color = (0, 0, 255) if light_state == "RED" else (0, 255, 255) if light_state == "YELLOW" else (0, 255, 0)
            cv2.rectangle(vis, (rx1, ry1), (rx2, ry2), light_color, 2)

            # رسم السيارات المتتبَّعة
            for obj in tracked_objs:
                x1, y1, x2, y2 = obj["bbox"]
                oid = obj["id"]
                pt = obj["point"]
                box_color = (0, 0, 255) if oid in judge.violated_ids else (255, 200, 0)
                cv2.rectangle(vis, (x1, y1), (x2, y2), box_color, 2)
                cv2.circle(vis, pt, 4, box_color, -1)
                cv2.putText(vis, f"ID {oid}", (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, box_color, 2)

            elapsed = max(1e-6, time.perf_counter() - t0)
            cur_fps = frame_count / elapsed
            hud = f"CLASSIC (MOG2) | t={pos_s:.1f}s | FEU={light_state} | VIOLATIONS={len(judge.events)} | FPS={cur_fps:.1f}"
            cv2.putText(vis, hud, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4)
            cv2.putText(vis, hud, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

            cv2.imshow("TrafficJudge AI - Classic Pipeline", vis)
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
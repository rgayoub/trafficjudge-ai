import json
import os
import cv2
from preprocessing import preprocess_frame
from traffic_light import TemporalTrafficLightDetector

with open(os.path.join("data", "config_rois.json"), "r", encoding="utf-8") as f:
    cfg = json.load(f)["rlr_occasions.mp4"]

video_path = os.path.join("data", "raw", "rlr_occasions.mp4")
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    raise FileNotFoundError(f"Video introuvable : {video_path}")

cap.set(cv2.CAP_PROP_POS_MSEC, cfg.get("start_time_s", 4.0) * 1000.0)
light_det = TemporalTrafficLightDetector(cfg["traffic_light_roi"], window_size=5, min_ratio=0.04)

sampled = 0
while sampled < 15:
    ret, frame = cap.read()
    if not ret:
        break
    pos_s = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
    _, _, stats = preprocess_frame(frame, blur_type="gaussian", ksize=5)
    smooth_state, raw_state, ratios = light_det.update(frame)
    print(
        f"t={pos_s:5.2f}s | lum={stats['mean_luminance']:6.1f} | std={stats['contrast_std']:5.1f} | "
        f"feu={smooth_state:7s} (brut={raw_state:7s}) | R={ratios['red']:.3f} Y={ratios['yellow']:.3f} G={ratios['green']:.3f}"
    )
    # Avancer d'environ 1 seconde entre deux affichages
    cap.set(cv2.CAP_PROP_POS_MSEC, (pos_s + 1.0) * 1000.0)
    sampled += 1

cap.release()
import cv2
import json
import os

VIDEO_NAME = "rlr_occasions.mp4"
VIDEO_PATH = os.path.join("data", "raw", VIDEO_NAME)
CONFIG_PATH = os.path.join("data", "config_rois.json")
START_MSEC = 4000  # Debut de la calibration a 4.0 secondes (apres l'intro YouTube)

points = []
step_names = [
    "1/4 : Cliquez sur le debut de la LIGNE D'ARRET (point A)",
    "2/4 : Cliquez sur la fin de la LIGNE D'ARRET (point B)",
    "3/4 : Cliquez sur le coin HAUT-GAUCHE du FEU",
    "4/4 : Cliquez sur le coin BAS-DROITE du FEU",
]


def mouse_callback(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
        points.append((x, y))
        print(f"Point {len(points)} enregistre : ({x}, {y})")


cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    raise FileNotFoundError(
        f"Impossible d'ouvrir {VIDEO_PATH}. Verifiez que le fichier est bien dans data/raw/."
    )

fps = cap.get(cv2.CAP_PROP_FPS)
if not fps or fps <= 0:
    fps = 30.0

cap.set(cv2.CAP_PROP_POS_MSEC, START_MSEC)
ret, frame = cap.read()
if not ret:
    # Repli sur la premiere frame si START_MSEC depasse la duree de la video
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    ret, frame = cap.read()
    actual_start_sec = 0.0
else:
    actual_start_sec = round(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0, 2)

cap.release()

if not ret:
    raise RuntimeError("Impossible de lire une frame exploitable de la video.")

cv2.namedWindow("Calibration ROI - TrafficJudge AI")
cv2.setMouseCallback("Calibration ROI - TrafficJudge AI", mouse_callback)

while True:
    display = frame.copy()

    if len(points) < 4:
        msg = step_names[len(points)]
        color = (0, 255, 255)
    else:
        msg = "Termine ! Appuyez sur [S] pour sauvegarder ou [R] pour recommencer."
        color = (0, 255, 0)

    cv2.putText(display, msg, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
    cv2.putText(display, msg, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    if len(points) >= 1:
        cv2.circle(display, points[0], 5, (0, 0, 255), -1)
    if len(points) >= 2:
        cv2.circle(display, points[1], 5, (0, 0, 255), -1)
        cv2.line(display, points[0], points[1], (0, 0, 255), 2)

    if len(points) >= 3:
        cv2.circle(display, points[2], 5, (255, 0, 0), -1)
    if len(points) == 4:
        cv2.rectangle(display, points[2], points[3], (255, 255, 0), 2)

    cv2.imshow("Calibration ROI - TrafficJudge AI", display)
    key = cv2.waitKey(20) & 0xFF

    if key == ord("r"):
        points.clear()
        print("Reinitialisation des points.")
    elif key == ord("s") and len(points) == 4:
        x1, y1 = points[2]
        x2, y2 = points[3]
        roi_data = {
            "start_time_s": actual_start_sec,
            "fps": round(float(fps), 2),
            "stop_line": {
                "A": list(points[0]),
                "B": list(points[1]),
            },
            "traffic_light_roi": {
                "x1": min(x1, x2),
                "y1": min(y1, y2),
                "x2": max(x1, x2),
                "y2": max(y1, y2),
            },
            "video_size": [frame.shape[1], frame.shape[0]],
        }

        config = {}
        if os.path.exists(CONFIG_PATH):
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                config = json.load(f)

        config[VIDEO_NAME] = roi_data
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=4)

        print(f"Sauvegarde reussie dans {CONFIG_PATH} pour {VIDEO_NAME}")
        break
    elif key == ord("q"):
        break

cv2.destroyAllWindows()
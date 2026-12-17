import ast
import json
import os
import cv2
import pandas as pd
import streamlit as st

st.set_page_config(page_title="TrafficJudge AI - Démo", layout="wide")

st.title("TrafficJudge AI — Démonstration")
st.markdown(
    "Comparaison interactive entre **Vision Classique (`MOG2`)** et "
    "**IA (`YOLOv8n + ByteTrack`)** pour la détection de franchissement de feu rouge."
)

CLASSIC_CSV = os.path.join("outputs", "classic_events.csv")
AI_CSV = os.path.join("outputs", "ai_events.csv")
CHART_PATH = os.path.join("outputs", "comparison_chart.png")
CLIPS_DIR = os.path.join("outputs", "clips")
CONFIG_PATH = os.path.join("data", "config_rois.json")
VIDEO_AI = os.path.join("outputs", "demo_ai_annotated_h264.mp4")
VIDEO_CLASSIC = os.path.join("outputs", "demo_classic_annotated_h264.mp4")


def draw_overlay(img_path: str, point_str: str | None = None):
    img = cv2.imread(img_path)
    if img is None:
        return None

    # Charger stop_line et traffic_light_roi depuis la clé "rlr_occasions.mp4"
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            raw_cfg = json.load(f)

        cfg = raw_cfg.get("rlr_occasions.mp4", raw_cfg)

        stop = cfg.get("stop_line", {})
        if "A" in stop and "B" in stop:
            pt_a = tuple(map(int, stop["A"]))
            pt_b = tuple(map(int, stop["B"]))
            cv2.line(img, pt_a, pt_b, (0, 0, 255), 3)  # Ligne rouge (BGR)

        tl = cfg.get("traffic_light_roi", {})
        if all(k in tl for k in ("x1", "y1", "x2", "y2")):
            cv2.rectangle(
                img,
                (int(tl["x1"]), int(tl["y1"])),
                (int(tl["x2"]), int(tl["y2"])),
                (0, 0, 255),
                2,
            )

    # Dessiner le point de contact (cx, y2) du véhicule
    if point_str:
        try:
            cx, cy = ast.literal_eval(point_str)
            cv2.circle(img, (int(cx), int(cy)), 7, (0, 255, 255), -1)  # Point jaune
        except Exception:
            pass

    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# Barre latérale
st.sidebar.header("Paramètres d'affichage")
methode = st.sidebar.radio(
    "Choisir le pipeline à inspecter :",
    ["Comparaison globale", "IA (YOLOv8n + ByteTrack)", "Classique (MOG2)"],
)

# Indicateurs clés
col1, col2, col3, col4 = st.columns(4)
col1.metric("F1-Score IA (test court)", "100.0% (2/2)", "+69.2 pts vs MOG2")
col2.metric("Faux Positifs (IA)", "0", "vs 9 pour MOG2")
col3.metric("F1-Score MOG2", "30.8%", "Bruit / ombres")
col4.metric("Vitesse CPU", "27.9 vs 15.0 FPS", "MOG2 plus rapide")

st.divider()

if methode == "Comparaison globale":
    st.subheader("Tableau comparatif des performances")
    df_comp = pd.DataFrame(
        {
            "Métrique": [
                "FPS moyen (CPU)",
                "Détections totales",
                "True Positives (TP)",
                "False Positives (FP)",
                "False Negatives (FN)",
                "Precision",
                "Recall",
                "F1-Score",
            ],
            "MOG2 (Classique)": [
                "27.90", "11", "2", "9", "0", "18.18%", "100.00%", "30.77%"
            ],
            "YOLOv8n + ByteTrack (IA)": [
                "15.00", "2", "2", "0", "0", "100.00%", "100.00%", "100.00%"
            ],
        }
    )
    st.dataframe(df_comp, use_container_width=True, hide_index=True)

    st.subheader("Démonstrations vidéo côte à côte")
    vcol1, vcol2 = st.columns(2)
    with vcol1:
        st.markdown("**IA — YOLOv8n + ByteTrack**")
        if os.path.exists(VIDEO_AI):
            st.video(VIDEO_AI)
        else:
            st.info(f"Vidéo introuvable ({VIDEO_AI}). Convertissez-la en H.264.")
    with vcol2:
        st.markdown("**Classique — MOG2**")
        if os.path.exists(VIDEO_CLASSIC):
            st.video(VIDEO_CLASSIC)
        else:
            st.info(f"Vidéo introuvable ({VIDEO_CLASSIC}). Convertissez-la en H.264.")

    if os.path.exists(CHART_PATH):
        st.subheader("Graphique comparatif")
        st.image(CHART_PATH, use_container_width=True)

    st.info(
        "**Analyse des limites :** MOG2 est plus rapide sur CPU mais ne reconnaît pas "
        "la sémantique d'un véhicule (le vent dans les arbres et les ombres génèrent des faux positifs). "
        "YOLOv8n + ByteTrack limite ces fausses alertes grâce à la détection ciblée des véhicules "
        "(`car`, `motorcycle`, `bus`, `truck`) et au suivi par ID stable."
    )

else:
    is_ai = "IA" in methode
    csv_path = AI_CSV if is_ai else CLASSIC_CSV
    video_path = VIDEO_AI if is_ai else VIDEO_CLASSIC
    prefix = "ai_yolo_bytetrack" if is_ai else "classic"

    st.subheader(f"Démonstration vidéo annotée — {methode}")
    if os.path.exists(video_path):
        st.video(video_path)
    else:
        st.warning(
            f"Vidéo introuvable ({video_path}). "
            "Assurez-vous d'avoir converti les vidéos en H.264."
        )

    st.subheader(f"Événements détectés — {methode}")
    df_events = pd.DataFrame()
    if os.path.exists(csv_path):
        df_events = pd.read_csv(csv_path)
        st.dataframe(df_events, use_container_width=True, hide_index=True)
    else:
        st.warning(f"Fichier introuvable : {csv_path}")

    st.subheader("Captures d'écran des franchissements détectés")
    if os.path.exists(CLIPS_DIR):
        imgs = sorted(
            [
                f for f in os.listdir(CLIPS_DIR)
                if f.endswith((".jpg", ".png")) and prefix in f
            ]
        )
        if imgs:
            cols = st.columns(2)
            for idx, img_name in enumerate(imgs):
                img_path = os.path.join(CLIPS_DIR, img_name)
                point_val = None
                if not df_events.empty and "evidence" in df_events.columns:
                    match = df_events[df_events["evidence"].astype(str).str.contains(img_name, na=False)]
                    if not match.empty and "point" in match.columns:
                        point_val = str(match.iloc[0]["point"])

                annotated = draw_overlay(img_path, point_val)
                with cols[idx % 2]:
                    if annotated is not None:
                        st.image(annotated, caption=img_name, use_container_width=True)
                    else:
                        st.image(img_path, caption=img_name, use_container_width=True)
        else:
            st.info("Aucune capture trouvée pour cette méthode dans outputs/clips/.")
    else:
        st.warning("Le dossier outputs/clips/ n'existe pas.")
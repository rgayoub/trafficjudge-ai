# TrafficJudge AI

Projet académique de vision par ordinateur comparant une approche **classique (`MOG2`)** et une approche **IA (`YOLOv8n + ByteTrack`)** pour la détection automatique de franchissement de feu rouge sur vidéo fixe.

## Objectif

Comparer les deux pipelines dans des conditions équitables en partageant exactement les mêmes composants de base :
- `data/config_rois.json` : coordonnées de la ligne d'arrêt (`stop_line`) et de la zone du feu tricolore (`traffic_light_roi`).
- `src/traffic_light.py` : détection de l'état du feu (`RED`, `YELLOW`, `GREEN`) via l'espace HSV, découpage en 3 tiers et vote majoritaire temporel.
- `src/judge_engine.py` : logique géométrique de franchissement (`signed_side`) appliquée au point de contact au sol `(cx, y2)`.

## Structure du projet

```text
trafficjudge-ai/
├── data/
│   ├── raw/rlr_occasions.mp4        # Vidéo source (non versionnée)
│   └── config_rois.json             # ROIs du feu et de la ligne d'arrêt
├── src/
│   ├── preprocessing.py             # Prétraitement vidéo
│   ├── traffic_light.py             # Détecteur de feu tricolore (HSV + vote temporel)
│   ├── judge_engine.py              # Moteur de décision de franchissement
│   ├── run_classic.py               # Pipeline classique : MOG2 + suivi centroïde
│   ├── run_ai.py                    # Pipeline IA : YOLOv8n + ByteTrack
│   ├── compare_results.py           # Calcul de Precision, Recall et F1-Score
│   ├── export_report.py             # Export du rapport comparatif PDF
│   └── generate_full_guide_pdf.py   # Génération du guide technique complet PDF
└── outputs/
    ├── classic_events.csv           # Infractions détectées par MOG2
    ├── ai_events.csv                # Infractions détectées par YOLOv8n + ByteTrack
    ├── comparison_report.txt        # Résumé chiffré
    ├── rapport_comparatif.pdf       # Rapport comparatif illustré
    └── guide_complet_trafficjudge_ai.pdf
```

## Installation

```bash
pip install opencv-python numpy ultralytics matplotlib reportlab
```

## Exécution

```bash
# 1. Pipeline classique (MOG2)
python src/run_classic.py

# 2. Pipeline IA (YOLOv8n + ByteTrack)
python src/run_ai.py

# 3. Comparaison quantitative
python src/compare_results.py

# 4. Génération des rapports PDF
python src/export_report.py
python src/generate_full_guide_pdf.py
```

## Résultats obtenus (sur 751 frames, CPU)

| Métrique | MOG2 (classique) | YOLOv8n + ByteTrack (IA) |
| --- | :---: | :---: |
| FPS moyen | 27.90 | 15.00 |
| Détections totales | 11 | 2 |
| True Positives (TP) | 2 | 2 |
| False Positives (FP) | 9 | 0 |
| False Negatives (FN) | 0 | 0 |
| Precision | 18.18% | 100.00% |
| Recall | 100.00% | 100.00% |
| F1-Score | 30.77% | 100.00% |

*Ground Truth de référence utilisé sur cet extrait : `[5.43, 23.53]` s (tolérance `+/- 1.5 s`).*

## Conclusion & limites

- **MOG2** est rapide sur CPU, mais sensible au bruit visuel (mouvement des arbres, ombres, variations lumineuses), ce qui génère des faux positifs.
- **YOLOv8n + ByteTrack** filtre uniquement les véhicules réels (`car`, `motorcycle`, `bus`, `truck`) et stabilise le suivi via des `ID` persistants, au prix d'un calcul plus lourd sur CPU.
- **Améliorations possibles :** ajout d'un filtre de direction (entrants vs sortants) et annotation manuelle frame par frame sur plusieurs vidéos.
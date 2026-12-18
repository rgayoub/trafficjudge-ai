# TrafficJudge AI — La VAR de la circulation routière

L’application compare le suivi par centroïde après soustraction de fond MOG2
et le suivi ByteTrack des véhicules détectés par YOLOv8n. Le feu est analysé
en HSV avec un vote temporel. Le point milieu du bas de la boîte sert à
détecter le franchissement de la ligne définie dans data/config_rois.json.

## Lancer la démonstration sous Windows

Télécharger [rlr_occasions.mp4](https://zenodo.org/records/14041920)
et placer la vidéo dans data/raw/. Depuis la racine du dépôt, avec Python 3.13,

    python -m venv .venv
    .venv/Scripts/python.exe -m pip install -r requirements.txt
    .venv/Scripts/python.exe -m streamlit run app.py

Annotation permet de revoir la source image par image. Comparaison et Replay VAR
utilisent les vidéos H.264 et outputs/duo.mp4. Vision Lab montre le masque
rouge et les contours. Évaluation compare les CSV aux annotations locales
ou importées et exporte les scores.

## Résultats de la série initiale

Évaluation exploratoire sur 751 images de 4 à 29 s à 30 images/s.
Les annotations locales (images 163 et 706, soit 5,433 et 23,533 s) ont été
revues après consultation des alertes. La comparaison temporelle un à un
avec une tolérance de ±1,5 s ne garantit pas l’identité du véhicule.
Une validation indépendante sur plusieurs scènes reste nécessaire.

| Méthode | Temps CPU | FPS | Alertes | TP | FP | FN | Précision | Rappel | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MOG2 | 37,55 s | 20,00 | 11 | 2 | 9 | 0 | 18,18 % | 100 % | 30,77 % |
| YOLOv8n + ByteTrack | 114,30 s | 6,57 | 2 | 2 | 0 | 0 | 100 % | 100 % | 100 % |

MOG2 traite environ 3,04 fois plus d’images par seconde sur cet essai.
Les deux méthodes retrouvent les deux passages. MOG2 produit neuf alertes supplémentaires.

## Reproduire les traitements

Avec l’environnement activé, lancer les commandes séparément.
Les traitements remplacent les sorties correspondantes.

    python src/run_classic.py
    python src/run_ai.py
    python src/export_demo_video.py

Les démonstrations couvrent 4 à 34 s. Conserver les versions H.264 et le duo
fournis ou les réencoder après modification des vidéos.

    python src/compare_results.py
    python src/export_report.py
    python src/generate_full_guide_pdf.py

Le guide, les temps CPU et le résumé texte décrivent la série initiale.
Après modification des annotations ou des CSV, recalculer les scores dans
Évaluation avant de mettre à jour les conclusions.

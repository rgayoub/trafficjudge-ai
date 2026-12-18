import plotly.graph_objects as go
from pathlib import Path
import json, subprocess
import cv2, imageio_ffmpeg, pandas as pd, streamlit as st

st.set_page_config(page_title="TrafficJudge • VAR",layout="wide")
O=Path("outputs")
source=Path("data/raw/rlr_occasions.mp4")
cfg=json.loads(Path("data/config_rois.json").read_text(encoding="utf8"))
cfg=cfg.get(source.name,cfg)
start=float(cfg.get("start_time_s",4))
fps=float(cfg.get("fps",30))

st.markdown('''
<style>

.block-container {
    max-width: 1550px;
    padding-top: 4rem;
    padding-left: 3rem;
    padding-right: 3rem;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg,#081827,#102C40);
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span {
    color: #E2E8F0 !important;
}

[data-testid="stSidebar"] [role="radiogroup"] {
    gap: 12px;
}

[data-testid="stSidebar"] [role="radiogroup"] label {
    background: #ffffff08;
    border-radius: 12px;
    padding: 15px;
    transition: all .2s;
}

[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background: #14B8A630;
    transform: translateX(4px);
}

[data-testid="stSidebar"] label:has(input:checked) {
    background: #0F766E !important;
    border-left: 4px solid #5EEAD4;
}

[data-testid="stMetric"] {
    border: 1px solid #94A3B833;
    border-radius: 18px;
    padding: 20px;
    background: linear-gradient(135deg,#14B8A610,transparent);
    box-shadow: 0 6px 20px #00000008;
    transition: all .25s;
}

[data-testid="stMetric"]:hover {
    transform: translateY(-4px);
    border-color: #14B8A6;
}

[data-testid="stMetricValue"] {
    font-size: 34px;
    font-weight: 750;
    color: #0D9488;
}

.stButton button,
.stDownloadButton button {
    border-radius: 12px;
    padding: 10px 20px;
    font-weight: 600;
    transition: all .2s;
}

.stButton button:hover,
.stDownloadButton button:hover {
    background: #0F766E;
    color: white;
    border-color: #0F766E;
}

video {
    border-radius: 18px;
    box-shadow: 0 8px 28px #00000020;
}

[data-testid="stDataFrame"] {
    border-radius: 14px;
    overflow: hidden;
}

[data-testid="stExpander"] {
    border-radius: 14px;
}

h1,h2,h3 {
    letter-spacing: -0.6px;
    font-weight: 700;
}

.tj-header {
    background: linear-gradient(115deg,#07182E,#103A50,#08776E);
    padding: 28px 32px;
    border-radius: 20px;
    margin-bottom: 24px;
    color: white;
}

.tj-label {
    font-size: 11px;
    letter-spacing: 3px;
    color: #5EEAD4;
    font-weight: 700;
}

.tj-title {
    font-size: 32px;
    font-weight: 800;
    margin: 8px 0;
    letter-spacing: -1px;
}

.tj-description {
    font-size: 14px;
    color: #D1E8ED;
}

@media(max-width:768px) {
    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }
    .tj-title {
        font-size: 24px;
    }
}

</style>
''',unsafe_allow_html=True)

st.markdown('\n<style>\n.stApp {\n    background:#080F1D;\n    color:#E2E8F0;\n}\n\n[data-testid="stHeader"] {\n    background:#080F1D;\n}\n\n[data-testid="stSidebar"] {\n    background:#0C192C !important;\n    border-right:1px solid #20314A;\n}\n\n[data-testid="stMetric"] {\n    background:#101E32 !important;\n    border:1px solid #243650 !important;\n    border-radius:18px;\n}\n\n[data-testid="stColumn"]:nth-child(1) [data-testid="stMetricValue"] {\n    color:#2DD4BF !important;\n}\n\n[data-testid="stColumn"]:nth-child(2) [data-testid="stMetricValue"] {\n    color:#FBBF24 !important;\n}\n\n[data-testid="stColumn"]:nth-child(3) [data-testid="stMetricValue"] {\n    color:#60A5FA !important;\n}\n\n[data-testid="stColumn"]:nth-child(4) [data-testid="stMetricValue"] {\n    color:#C084FC !important;\n}\n\n[data-testid="stSidebar"] [role="radiogroup"] label {\n    width:100%;\n    min-height:48px;\n    font-weight:600;\n}\n\n[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {\n    background:#134E4A !important;\n}\n\n[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {\n    display:none;\n}\n\n.tj-header {\n    background:linear-gradient(120deg,#102744,#104850,#0F766E);\n    border:1px solid #23736E;\n    padding:24px 30px;\n    border-radius:20px;\n}\n\n[data-testid="stDataFrame"] {\n    border:1px solid #263954;\n    border-radius:14px;\n}\n\n.stDownloadButton button {\n    background:#103B40;\n    color:#5EEAD4;\n    border:1px solid #146B66;\n}\n\nh2,h3 {\n    color:#F1F5F9 !important;\n}\n\n[data-testid="stCaptionContainer"] p {\n    color:#A5B4CA !important;\n}\n\n</style>\n',unsafe_allow_html=True)


st.markdown('''
<style>

.tj-header {
    padding:18px 26px !important;
    margin-bottom:12px !important;
}

.tj-title {
    font-size:28px !important;
    margin:5px 0 !important;
}

[data-testid="stMetric"] {
    padding:16px 20px !important;
}

[data-testid="stMetricValue"] {
    font-size:29px !important;
}

[data-testid="stPlotlyChart"] {
    border-radius:16px;
    overflow:hidden;
    border:1px solid #243650;
}

[data-testid="stSidebar"] [role="radiogroup"] {
    width:100%;
}

[data-testid="stSidebar"] [role="radiogroup"] label {
    width:100% !important;
    min-width:190px;
}

[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    box-shadow:0 4px 18px #14B8A622;
}

</style>
''',unsafe_allow_html=True)

st.markdown('''
<style>

.block-container {
    max-width:1550px;
    padding-top:3.6rem !important;
}

.tj-header {
    padding:14px 24px !important;
    margin-bottom:8px !important;
    border-radius:16px !important;
}

.tj-title {
    font-size:26px !important;
}

[data-testid="stSidebar"] .stButton button {
    justify-content:flex-start !important;
    padding:14px 18px !important;
    border-radius:12px !important;
    min-height:46px;
}

[data-testid="stSidebar"] .stButton button[kind="secondary"] {
    background:transparent !important;
    border:1px solid transparent !important;
}

[data-testid="stSidebar"] .stButton button[kind="secondary"]:hover {
    background:#19354C !important;
}

[data-testid="stSidebar"] .stButton button[kind="primary"] {
    background:#115E59 !important;
    border:1px solid #14B8A6 !important;
    border-left:4px solid #5EEAD4 !important;
}

[data-testid="stSidebar"] .stButton button p {
    font-size:15px !important;
    font-weight:600 !important;
}

[data-testid="stMetric"] {
    padding:14px 18px !important;
}

[data-testid="stMetricValue"] {
    font-size:28px !important;
}

[data-testid="stImage"] img {
    border-radius:14px;
}

[data-testid="stExpander"] {
    border:1px solid #263954;
    border-radius:14px;
}

[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius:16px;
}

video {
    border:1px solid #263954;
    border-radius:16px !important;
}

</style>
''',unsafe_allow_html=True)

with st.sidebar:
    st.markdown('''
    <div style="padding:12px 0 30px">
        <div style="font-size:25px;font-weight:800;color:white">
        TrafficJudge <b style="color:#5EEAD4">AI</b>
        </div>
        <div style="font-size:11px;letter-spacing:3px;color:#8CAEC4">
        COMPUTER VISION
        </div>
    </div>
    ''',unsafe_allow_html=True)

    st.caption("ESPACE DE TRAVAIL")


    pages = {
        "Comparaison":"compare",
        "Replay VAR":"replay",
        "Annotation":"edit_note",
        "Vision Lab":"science",
        "Évaluation":"monitoring"
    }

    if "active_page" not in st.session_state:
        st.session_state.active_page="Comparaison"

    def navigate(name):
        st.session_state.active_page=name

    for name,icon in pages.items():
        st.button(
            name,
            icon=f":material/{icon}:",
            width="stretch",
            type="primary" if st.session_state.active_page==name else "secondary",
            on_click=navigate,
            args=(name,),
            key="nav6_"+name
        )

    page=st.session_state.active_page

    st.divider()

    st.caption("SOURCE VIDÉO")
    st.markdown("**rlr_occasions.mp4**")
    st.caption("1280 × 720 pixels")
    st.caption("30 images par seconde")

    st.divider()

    st.caption("MOTEURS DE DÉTECTION")
    st.markdown("● YOLOv8n + ByteTrack")
    st.markdown("● MOG2")

titles = {
    "Comparaison": ("Comparaison vidéo","Observer les deux méthodes sur une même séquence."),
    "Replay VAR": ("Replay VAR","Examiner chaque alerte au ralenti."),
    "Annotation": ("Annotation manuelle","Construire les références image par image."),
    "Vision Lab": ("Vision Lab","Explorer les traitements de vision par ordinateur."),
    "Évaluation": ("Performances et évaluation","Mesurer la qualité et la vitesse des deux méthodes.")
}

title, description = titles[page]

st.markdown(f'''
<div class="tj-header">
    <div class="tj-label">TRAFFICJUDGE AI / ANALYSE VIDÉO</div>
    <div class="tj-title">{title}</div>
    <div class="tj-description">{description}</div>
</div>
''',unsafe_allow_html=True)

frames=[]
for method,key in [('IA','ai'),('MOG2','classic')]:
    df=pd.read_csv(O/f'{key}_events.csv')
    df['Méthode']=method
    frames.append(df)
events=pd.concat(frames,ignore_index=True).sort_values('timestamp_s')
ref=O/'annotations_var.json'
if not ref.exists() and (O/'annotations_var.json').exists():
    ref.write_bytes((O/'annotations_var.json').read_bytes())
marks=json.loads(ref.read_text(encoding='utf8')) if ref.exists() else []
def save():
    tmp=ref.with_suffix('.tmp')
    tmp.write_text(json.dumps(marks,ensure_ascii=False,indent=2),encoding='utf8')
    tmp.replace(ref)

def evaluate(pred,gt,tol):
    pred,gt=sorted(pred),sorted(gt)
    i=j=0
    pairs=[]
    while i<len(pred) or j<len(gt):
        if j==len(gt) or (i<len(pred) and pred[i]<gt[j]-tol):
            pairs.append(('FP',pred[i],None))
            i+=1
        elif i==len(pred) or pred[i]>gt[j]+tol:
            pairs.append(('FN',None,gt[j]))
            j+=1
        else:
            pairs.append(('TP',pred[i],gt[j]))
            i+=1
            j+=1
    tp=sum(x[0]=='TP' for x in pairs)
    p,g=len(pred),len(gt)
    return [tp,p-tp,g-tp,100*tp/p if p else None,100*tp/g if g else None,200*tp/(p+g) if p+g else None],pairs

if page=='Annotation':
    st.subheader('Relecture sans prédictions • 4 à 29 s')
    st.write("Observer les voies régies par le feu. Marquer chaque véhicule une fois, à la première image où le milieu du bas du véhicule franchit la ligne dans le sens contrôlé au rouge. Écarter le trafic transversal.")
    @st.cache_data(show_spinner='Préparation de la vidéo source…')
    def raw_clip(stamp):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'source.mp4'
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-ss','4','-i',str(source),'-frames:v','751','-an','-c:v','libx264','-preset','veryfast','-pix_fmt','yuv420p',str(path)],check=True)
            return path.read_bytes()
    with st.expander('1 • Lire la séquence complète • ajouter 4 s au temps du lecteur',expanded=False):
        st.video(raw_clip(source.stat().st_mtime_ns))
    st.markdown('#### 2 • Vérifier image par image')
    def move(step):
        st.session_state.position=max(120,min(870,st.session_state.get('position',120)+step))
    for c,k in zip(st.columns(4),[-30,-1,1,30]):
        c.button(f'{k:+d} images' if abs(k)>1 else f'{k:+d} image',on_click=move,args=(k,))
    n=st.slider('Image source • 30 images par seconde',120,870,key='position')
    cap=cv2.VideoCapture(str(source))
    cap.set(cv2.CAP_PROP_POS_FRAMES,n)
    ok,img=cap.read()
    cap.release()
    if not ok: st.error('Lecture impossible'); st.stop()
    left,right=st.columns([3,1])
    r=cfg['traffic_light_roi']
    crop=img[r['y1']:r['y2'],r['x1']:r['x2']].copy()
    if right.checkbox('Repère de ligne',True):
        cv2.line(img,tuple(cfg['stop_line']['A']),tuple(cfg['stop_line']['B']),(255,220,0),2)
    left.image(img,channels='BGR',caption=f'Image {n} · source {n/30:.2f} s · lecteur {(n-120)/30:.2f} s')
    right.image(crop,channels='BGR',width=85,caption='Feu observé')
    lane=right.text_input('Voie ou repère','voie 1').strip()
    if right.button('Ajouter le passage',type='primary'):
        if lane and [n,lane] not in marks:
            marks.append([n,lane])
            marks.sort()
            save()
        else: right.warning('Repère vide ou déjà enregistré.')
    st.caption('Enregistrement local automatique dans outputs/annotations_var.json. ')
    if marks:
        rm=st.selectbox('Corriger une saisie',range(len(marks)),format_func=lambda i:f'{marks[i][0]/30:.2f} s · {marks[i][1]}')
        if st.button('Retirer cette saisie'):
            marks.pop(rm)
            save()
            st.rerun()
        table=pd.DataFrame([[source.name,round(f/30,3),'RED',1,v] for f,v in marks],columns=['video','timestamp_s','light_state','is_rlr','notes'])
        st.dataframe(table,hide_index=True)
        st.download_button('Exporter les annotations',table.to_csv(index=False).encode('utf-8-sig'),'annotations_var.csv','text/csv')
    st.info('Après relecture complète, ouvrir Évaluation. Pour une validation indépendante, faire annoter par une personne qui ignore les résultats.')
    st.stop()
if page in ['Comparaison','Évaluation']:
    for col,lab,val in zip(st.columns(4),['Alertes IA','Alertes MOG2','Images analysées par méthode','Durée analysée'],[len(frames[0]),len(frames[1]),751,'25 s']):
        col.metric(lab,val)
    st.caption("CSV des essais de 4 à 29 s • Alertes à vérifier manuellement. Les vidéos de démonstration couvrent 4 à 34 s.")
if page=='Comparaison':
    choice=st.segmented_control('Affichage',['Duo synchronisé','IA','MOG2'],default='Duo synchronisé') or 'Duo synchronisé'
    if choice=='Duo synchronisé':
        st.caption('Gauche • YOLOv8n + ByteTrack     /     Droite • MOG2')
        st.video(str(O/'duo.mp4'))
    else:
        key='ai' if choice=='IA' else 'classic'
        st.video(str(O/f'demo_{key}_annotated_h264.mp4'))
    st.caption('IA   🟢 En mouvement    🟡 Arrêt    🔴 Franchissement signalé au rouge')

elif page=='Replay VAR':

    if events.empty:
        st.info("Aucune alerte disponible.")
        st.stop()



    method = st.segmented_control(
        "Filtrer les alertes",
        ["Toutes","IA","MOG2"],
        default="Toutes",
        key="var_filter"
    ) or "Toutes"

    df = events.copy()

    if method != "Toutes":
        df = df[df["Méthode"] == method]

    df = df.sort_values("timestamp_s").reset_index(drop=True)

    if df.empty:
        st.warning("Aucune alerte pour cette méthode.")
        st.stop()

    total = len(df)

    state_key = "var_position_" + method

    if state_key not in st.session_state:
        st.session_state[state_key] = 0

    if st.session_state[state_key] >= total:
        st.session_state[state_key] = 0

    def change_event(step):
        st.session_state[state_key] = (
            st.session_state[state_key] + step
        ) % total

    c1,c2,c3 = st.columns([1,3,1])

    with c1:
        st.button(
            "← Précédente",
            on_click=change_event,
            args=(-1,),
            width="stretch",
            key="var_previous"
        )

    with c2:
        idx = st.selectbox(
            "Alerte sélectionnée",
            options=list(range(total)),
            key=state_key,
            label_visibility="collapsed",
            format_func=lambda i:
                f"{i+1:02d}/{total:02d}   •   {df.iloc[i]['timestamp_s']:.2f} s   •   {df.iloc[i]['Méthode']}   •   ID {df.iloc[i]['track_id']}"
        )

    with c3:
        st.button(
            "Suivante →",
            on_click=change_event,
            args=(1,),
            width="stretch",
            key="var_next"
        )

    ev = df.iloc[idx]
    t = float(ev["timestamp_s"])
    vehicle_id = int(ev["track_id"])


    player,side=st.columns([3,1],gap="medium")

    with side:
        with st.container(border=True):
            st.caption("FICHE DU SIGNALEMENT")
            st.subheader(f"Véhicule ID {vehicle_id}")

            st.markdown(
                f"**Méthode** · {ev['Méthode']}"
            )

            st.markdown(
                f"**Instant** · {t:.2f} s"
            )

            light={
                "RED":"Rouge",
                "GREEN":"Vert",
                "YELLOW":"Jaune"
            }.get(str(ev["light_state"]),str(ev["light_state"]))

            st.markdown(f"**Feu** · {light}")
            st.caption(f"Point de contact {ev['point']}")

            st.divider()

            speed=st.segmented_control(
                "Vitesse",
                [1.0,0.5,0.25],
                default=1.0,
                format_func=lambda x:f"×{x:g}",
                key="speed6"
            ) or 1.0

            duration=st.selectbox(
                "Durée source",
                [2.5,4.0,6.0],
                format_func=lambda x:f"{x:g} secondes",
                key="duration6"
            )

            st.caption(
                f"Durée de lecture estimée · {duration/speed:g} s"
            )

    @st.cache_data(max_entries=8,show_spinner="Préparation du replay VAR…")
    def replay_v5(t,speed,duration,stamp):

        import tempfile

        offset = max(0,min(t-start-duration/2,30-duration))

        with tempfile.TemporaryDirectory() as d:

            video_path = Path(d)/"var.mp4"

            subprocess.run([
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-loglevel","error",
                "-ss",str(offset),
                "-t",str(duration),
                "-i",str(O/"duo.mp4"),
                "-vf",f"setpts=(PTS-STARTPTS)/{speed}",
                "-an",
                "-c:v","libx264",
                "-preset","ultrafast",
                "-pix_fmt","yuv420p",
                str(video_path)
            ],check=True)

            return video_path.read_bytes()

    if not (O/"duo.mp4").exists():
        st.error("La vidéo synchronisée duo.mp4 est introuvable.")
        st.stop()

    clip = replay_v5(
        t,speed,duration,
        (O/"duo.mp4").stat().st_mtime_ns
    )


    with player:
        x,y=st.columns(2)
        x.markdown("**:green[IA] · YOLOv8n + ByteTrack**")
        y.markdown("**:orange[MOG2] · Vision classique**")

        st.video(clip)

        st.download_button(
            "Télécharger le replay",
            clip,
            f"VAR_ID{vehicle_id}_{t:.2f}s.mp4",
            "video/mp4",
            icon=":material/download:"
        )

    st.markdown("#### Chronologie des alertes")

    fig = go.Figure()

    for name,color in [
        ("IA","#2DD4BF"),
        ("MOG2","#FBBF24")
    ]:

        part = df[df["Méthode"]==name]

        if not part.empty:

            fig.add_trace(go.Scatter(
                x=part["timestamp_s"],
                y=[name]*len(part),
                mode="markers",
                name=name,
                customdata=part[["track_id","light_state"]].values,
                marker=dict(
                    size=15,
                    color=color,
                    line=dict(width=2,color="#0F172A")
                ),
                hovertemplate=(
                    "<b>"+name+"</b><br>"
                    "Instant : %{x:.2f} s<br>"
                    "Véhicule : ID %{customdata[0]}<br>"
                    "Feu : %{customdata[1]}"
                    "<extra></extra>"
                )
            ))

    fig.add_vline(
        x=t,
        line_width=2,
        line_dash="dash",
        line_color="#F8FAFC"
    )

    fig.add_annotation(
        x=t,
        y=1.12,
        yref="paper",
        text=f"{t:.2f} s",
        showarrow=False,
        bgcolor="#0F766E",
        font=dict(color="white",size=12),
        borderpad=5
    )

    fig.update_layout(
        height=175,
        paper_bgcolor="#101E32",
        plot_bgcolor="#101E32",
        font=dict(color="#CBD5E1"),
        margin=dict(l=60,r=35,t=42,b=40),
        showlegend=False,
        hovermode="closest",
        xaxis=dict(
            range=[3.5,29.5],
            dtick=2,
            ticksuffix=" s",
            gridcolor="#263954",
            zeroline=False
        ),
        yaxis=dict(
            type="category",
            gridcolor="#263954"
        )
    )

    st.plotly_chart(
        fig,
        width="stretch",
        config={"displayModeBar":False}
    )

    st.caption(
        "Timeline des signalements • Survoler un point pour consulter ses informations. La ligne verticale indique le replay sélectionné."
    )

    evidence = Path(str(ev["evidence"]))

    if evidence.is_file():
        with st.expander("Voir la capture originale du signalement"):
            st.image(str(evidence),width="stretch")

            st.download_button(
                "Télécharger la capture",
                evidence.read_bytes(),
                evidence.name,
                "image/jpeg"
            )


    with st.expander("Journal des alertes et export CSV",expanded=False):
        st.divider()



        st.caption(
            f"{total} signalement(s) affiché(s). Une alerte automatique nécessite une vérification avant validation."
        )

        table = df[
            ["Méthode","timestamp_s","track_id","light_state","point"]
        ].rename(columns={
            "timestamp_s":"Temps (s)",
            "track_id":"ID véhicule",
            "light_state":"Feu",
            "point":"Coordonnées"
        })

        st.dataframe(
            table,
            hide_index=True,
            width="stretch"
        )

        st.download_button(
            "↓ Exporter les alertes filtrées",
            df.to_csv(index=False).encode("utf-8-sig"),
            "alertes_var.csv",
            "text/csv"
        )

elif page=='Vision Lab':
    n=st.slider('Image source',round(start*fps),round((start+30)*fps)-1,round(5.43*fps))
    cap=cv2.VideoCapture(str(source))
    cap.set(1,n)
    ok,img=cap.read()
    cap.release()
    if not ok: st.error('Image inaccessible'); st.stop()

    st.markdown("#### Laboratoire de traitement d'image")

    col1,col2,col3=st.columns([2,1,2])

    with col1:
        treatment=st.selectbox(
            "Transformation",
            ["Contours Canny","Niveaux de gris","Flou gaussien","Seuillage Otsu","Contours Sobel"]
        )

    with col2:
        kernel=st.selectbox(
            "Noyau gaussien",
            [3,5,7,9,11,15],
            index=1
        )

    with col3:
        low,high=st.slider(
            "Seuils Canny",
            0,255,(60,150),
            disabled=treatment!="Contours Canny"
        )

    gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    blur=cv2.GaussianBlur(gray,(kernel,kernel),0)
    edges=cv2.Canny(blur,low,high)

    if treatment=="Contours Canny":
        result=edges

    elif treatment=="Niveaux de gris":
        result=gray

    elif treatment=="Flou gaussien":
        result=blur

    elif treatment=="Seuillage Otsu":
        threshold,result=cv2.threshold(
            blur,0,255,
            cv2.THRESH_BINARY+cv2.THRESH_OTSU
        )

    else:
        gx=cv2.Sobel(blur,cv2.CV_32F,1,0,ksize=3)
        gy=cv2.Sobel(blur,cv2.CV_32F,0,1,ksize=3)
        result=cv2.convertScaleAbs(cv2.magnitude(gx,gy))

    roi=cfg['traffic_light_roi']
    crop=img[roi['y1']:roi['y2'],roi['x1']:roi['x2']]
    hsv=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
    red=cv2.inRange(hsv,(0,70,80),(10,255,255)) | cv2.inRange(hsv,(170,70,80),(179,255,255))
    a,b=st.columns(2)
    a.image(img,channels='BGR',caption=f'Source • {n/fps:.2f} s')

    b.image(result,caption=treatment)

    k1,k2,k3,k4=st.columns(4)

    k1.metric("Image",n)
    k2.metric("Instant",f"{n/fps:.2f} s")
    k3.metric("Luminosité moyenne",f"{gray.mean():.1f}")
    k4.metric("Écart-type",f"{gray.std():.1f}")

    st.divider()
    st.markdown("#### Analyse du feu et distribution des intensités")

    a,b,c=st.columns([1,1,4])
    a.image(crop,channels='BGR',width=105,caption='Feu')
    b.image(red,width=105,caption='Rouge HSV')
    c.caption(f'Niveaux de gris • moyenne {gray.mean():.1f} • écart-type {gray.std():.1f}')
    c.line_chart(pd.DataFrame({'Pixels':cv2.calcHist([gray],[0],None,[256],[0,256]).ravel()}),height=175)
    st.caption('Le masque illustre le seuillage du rouge sur la zone complète. Le détecteur utilise aussi la position et un vote temporel.')
else:
    st.subheader('Performances expérimentales • CPU')
    report=pd.DataFrame({'Méthode':['MOG2','YOLOv8n + ByteTrack'],'Temps (s)':[37.55,114.30],'Alertes':[len(frames[1]),len(frames[0])]})
    report['FPS']=(751/report['Temps (s)']).round(2)
    st.dataframe(report,hide_index=True)

    fig=go.Figure()

    fig.add_trace(go.Bar(
        y=["MOG2","YOLOv8n + ByteTrack"],
        x=report["FPS"],
        orientation="h",
        marker_color=["#FBBF24","#2DD4BF"],
        text=[f"{v:.2f} FPS" for v in report["FPS"]],
        textposition="outside",
        textfont=dict(size=15,color="#E2E8F0"),
        hovertemplate="%{y}<br>%{x:.2f} FPS<extra></extra>"
    ))

    fig.update_layout(
        height=235,
        paper_bgcolor="#101E32",
        plot_bgcolor="#101E32",
        font=dict(color="#E2E8F0"),
        margin=dict(l=20,r=30,t=35,b=25),
        xaxis=dict(range=[0,max(report["FPS"])*1.30],
                   gridcolor="#263954"),
        yaxis=dict(showgrid=False),
        bargap=.45,
        showlegend=False
    )

    st.plotly_chart(fig,width="stretch",config={"displayModeBar":False})

    ratio=report["FPS"].iloc[0]/report["FPS"].iloc[1]

    st.info(f"MOG2 traite {ratio:.2f} fois plus d'images par seconde sur cet essai CPU.")
    st.caption('Temps CPU des essais initiaux, conservés comme référence. Les alertes proviennent des CSV locaux.')
    mode=st.radio('Références',['Annotations locales','Importer un CSV'])
    times=[round(n/30,3) for n,_ in marks]
    if mode=='Importer un CSV':
        f=st.file_uploader('video, timestamp_s, is_rlr',type='csv')
        if not f: st.stop()
        try:
            data=pd.read_csv(f)
            data=data[data.video==source.name]
            if data.empty or not data.is_rlr.isin([0,1]).all(): raise ValueError
            ts=pd.to_numeric(data.timestamp_s)
            if ts.isna().any(): raise ValueError
            times=ts[(data.is_rlr==1)&ts.between(4,29)].tolist()
        except (ValueError,AttributeError,KeyError):
            st.error('Vérifier le nom de vidéo, les colonnes, les temps et les valeurs 0/1.')
            st.stop()
    st.write(f'{len(times)} passages de référence entre 4 et 29 s.')
    st.caption('Le rapport initial et le CSV initial divergent. Les scores dépendent des annotations choisies. Une relecture après consultation des résultats reste exploratoire.')
    if not st.checkbox('La totalité des 25 secondes a été revue et les annotations sont complètes.',key='review'+str(times)+mode): st.stop()
    tol=st.slider('Tolérance temporelle (s)',0.,2.,1.5,.05)
    rows,detail=[],[]
    for method,df in zip(['IA','MOG2'],frames):
        scores,pairs=evaluate(df.loc[df.timestamp_s.between(4,29),'timestamp_s'],times,tol)
        rows.append([method,tol,*scores])
        detail.extend([[method,*p] for p in pairs])
    summary=pd.DataFrame(rows,columns=['Méthode','Tolérance (s)','TP','FP','FN','Précision %','Rappel %','F1 %']).round(2)

    st.divider()
    st.subheader("Analyse comparative des performances")

    left,right=st.columns(2)

    labels=["Précision %","Rappel %","F1 %"]
    colors=["#2DD4BF","#FBBF24"]

    fig=go.Figure()

    for idx,row in summary.iterrows():
        vals=[row[k] for k in labels]
        fig.add_trace(go.Bar(
            name=row["Méthode"],
            x=["Précision","Rappel","F1-score"],
            y=vals,
            marker_color=colors[idx],
            text=[f"{v:.1f}%" if pd.notna(v) else "N/D" for v in vals],
            textposition="outside"
        ))

    fig.update_layout(
        title="Qualité de détection",
        barmode="group",
        height=365,
        paper_bgcolor="#101E32",
        plot_bgcolor="#101E32",
        font=dict(color="#E2E8F0"),
        yaxis=dict(range=[0,125],gridcolor="#263954"),
        legend=dict(orientation="h",y=-.15),
        margin=dict(l=35,r=20,t=55,b=55)
    )

    left.plotly_chart(fig,width="stretch",
                      config={"displayModeBar":False})

    radar=go.Figure()

    for idx,row in summary.iterrows():
        vals=[row[k] for k in labels]
        if all(pd.notna(v) for v in vals):
            radar.add_trace(go.Scatterpolar(
                r=vals+[vals[0]],
                theta=["Précision","Rappel","F1-score","Précision"],
                fill="toself",
                name=row["Méthode"],
                line=dict(color=colors[idx],width=3)
            ))

    radar.update_layout(
        title="Profil des performances",
        height=365,
        paper_bgcolor="#101E32",
        font=dict(color="#E2E8F0"),
        polar=dict(
            bgcolor="#101E32",
            radialaxis=dict(
                visible=True,range=[0,100],
                gridcolor="#354963"
            ),
            angularaxis=dict(gridcolor="#354963")
        ),
        legend=dict(orientation="h",y=-.15),
        margin=dict(l=65,r=65,t=75,b=60)
    )

    right.plotly_chart(radar,width="stretch",
                       config={"displayModeBar":False})

    st.subheader("Synthèse des résultats")

    x,y,z=st.columns(3)

    f1_ai=summary.iloc[0]["F1 %"]
    f1_mog=summary.iloc[1]["F1 %"]

    x.metric("F1-score IA",
             f"{f1_ai:.2f} %" if pd.notna(f1_ai) else "N/D")

    y.metric("F1-score MOG2",
             f"{f1_mog:.2f} %" if pd.notna(f1_mog) else "N/D")

    z.metric("Écart de F1-score",
             f"{f1_ai-f1_mog:+.2f} pts"
             if pd.notna(f1_ai) and pd.notna(f1_mog) else "N/D")

    st.caption("Résultats exploratoires limités à la séquence évaluée.")


    st.dataframe(summary,hide_index=True)
    st.download_button('Exporter les scores',summary.to_csv(index=False).encode('utf-8-sig'),'scores_var.csv','text/csv')
    st.caption('Appariement temporel chronologique un à un. TP = correspondance, FP = alerte sans référence, FN = passage manqué. Deux véhicules proches dans le temps peuvent être confondus.')
    details=pd.DataFrame(detail,columns=['Méthode','Classe','Alerte (s)','Référence (s)'])
    st.dataframe(details,hide_index=True)
    st.download_button('Exporter le détail',details.to_csv(index=False).encode('utf-8-sig'),'erreurs_var.csv','text/csv')

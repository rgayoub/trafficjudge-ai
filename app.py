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
st.markdown("""<style>
.block-container{max-width:1450px;padding-top:2.7rem}
[data-testid="stMetric"]{border:1px solid #8295aa55;border-radius:14px;padding:14px}
</style><div style="background:linear-gradient(115deg,#07182e,#124953);padding:24px 30px;border-radius:16px;color:white">
<div style="letter-spacing:3px;color:#78ebcc;font-size:12px">VISION PAR ORDINATEUR &nbsp; / &nbsp; ANALYSE VIDÉO</div>
<div style="font-size:34px;font-weight:700">TrafficJudge AI &nbsp;·&nbsp; VAR</div>
Caméra fixe &nbsp; / &nbsp; YOLOv8n + ByteTrack &nbsp; / &nbsp; MOG2</div><br>""",unsafe_allow_html=True)
frames=[]
for method,key in [('IA','ai'),('MOG2','classic')]:
    df=pd.read_csv(O/f'{key}_events.csv')
    df['Méthode']=method
    frames.append(df)
events=pd.concat(frames,ignore_index=True).sort_values('timestamp_s')
page=st.radio('Navigation',['Annotation','Comparaison','Replay VAR','Vision Lab','Évaluation'],horizontal=True,label_visibility='collapsed')
ref=O/'annotations_var.json'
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
    with st.expander('1 • Lire la séquence complète • ajouter 4 s au temps du lecteur',expanded=True):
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
    st.caption('Enregistrement local automatique dans outputs/annotations_var.json. Les annotations originales sont conservées.')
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
for col,lab,val in zip(st.columns(4),['Alertes IA','Alertes MOG2','Images analysées par méthode','Durée analysée'],[len(frames[0]),len(frames[1]),751,'25 s']):
    col.metric(lab,val)
st.caption("CSV des essais de 4 à 29 s • Alertes à vérifier manuellement. Les vidéos de démonstration couvrent 4 à 34 s.")
if page=='Comparaison':
    choice=st.selectbox('Affichage',['Duo synchronisé','IA','MOG2'])
    if choice=='Duo synchronisé':
        st.caption('Gauche • YOLOv8n + ByteTrack     /     Droite • MOG2')
        st.video(str(O/'duo.mp4'))
    else:
        key='ai' if choice=='IA' else 'classic'
        st.video(str(O/f'demo_{key}_annotated_h264.mp4'))
    st.caption('IA   🟢 En mouvement    🟡 Arrêt    🔴 Franchissement signalé au rouge')
elif page=='Replay VAR':
    if events.empty: st.info('Aucune alerte'); st.stop()
    i=st.selectbox('Alerte à revoir',events.index.tolist(),format_func=lambda i:f"{events.loc[i,'timestamp_s']:.2f} s   •   {events.loc[i,'Méthode']}   •   ID {events.loc[i,'track_id']}")
    ev=events.loc[i]
    t=float(ev.timestamp_s)
    st.caption(f"Feu {ev.light_state} • Point {ev.point} • Identifiant du CSV, susceptible de varier lors du réexport.")
    speed=st.radio('Vitesse',[1.0,0.5,0.25],horizontal=True)
    @st.cache_data(max_entries=6)
    def replay(t,speed,stamp):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'replay.mp4'
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-ss',str(max(0,t-start-1.25)),'-t','2.5','-i',str(O/'duo.mp4'),'-vf',f'setpts=(PTS-STARTPTS)/{speed}','-an','-c:v','libx264','-preset','ultrafast','-pix_fmt','yuv420p',str(p)],check=True)
            return p.read_bytes()
    clip=replay(t,speed,(O/'duo.mp4').stat().st_mtime_ns)
    st.video(clip)
    st.download_button('Télécharger cet extrait',clip,f'VAR_{t:.2f}.mp4','video/mp4')
    if Path(ev.evidence).is_file():
        with st.expander('Capture originale du signalement'):
            st.image(str(ev.evidence))
    st.dataframe(events[['Méthode','timestamp_s','track_id','light_state','point']],hide_index=True)
    st.download_button('Exporter les alertes',events.to_csv(index=False).encode('utf-8-sig'),'alertes.csv','text/csv')
elif page=='Vision Lab':
    n=st.slider('Image source',round(start*fps),round((start+30)*fps)-1,round(5.43*fps))
    cap=cv2.VideoCapture(str(source))
    cap.set(1,n)
    ok,img=cap.read()
    cap.release()
    if not ok: st.error('Image inaccessible'); st.stop()
    gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    blur=cv2.GaussianBlur(gray,(5,5),0)
    edges=cv2.Canny(blur,60,150)
    roi=cfg['traffic_light_roi']
    crop=img[roi['y1']:roi['y2'],roi['x1']:roi['x2']]
    hsv=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
    red=cv2.inRange(hsv,(0,70,80),(10,255,255)) | cv2.inRange(hsv,(170,70,80),(179,255,255))
    a,b=st.columns(2)
    a.image(img,channels='BGR',caption=f'Source • {n/fps:.2f} s')
    b.image(edges,caption='Gaussien 5 × 5 puis Canny 60 / 150 pour isoler les contours')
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
    st.bar_chart(report.set_index('Méthode')['FPS'],horizontal=True)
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
    st.dataframe(summary,hide_index=True)
    st.download_button('Exporter les scores',summary.to_csv(index=False).encode('utf-8-sig'),'scores_var.csv','text/csv')
    st.caption('Appariement temporel chronologique un à un. TP = correspondance, FP = alerte sans référence, FN = passage manqué. Deux véhicules proches dans le temps peuvent être confondus.')
    details=pd.DataFrame(detail,columns=['Méthode','Classe','Alerte (s)','Référence (s)'])
    st.dataframe(details,hide_index=True)
    st.download_button('Exporter le détail',details.to_csv(index=False).encode('utf-8-sig'),'erreurs_var.csv','text/csv')

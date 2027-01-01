import base64
import csv
import html
import io
import os
import shutil
import sqlite3
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

# Shim de compatibilité pour streamlit-drawable-canvas sur Streamlit >= 1.40
try:
    import streamlit.elements.image as _st_img

    if not hasattr(_st_img, "image_to_url"):
        def _image_to_url(image, width, clamp, channels, output_format, image_id):
            pil_img = image.convert("RGB") if isinstance(image, Image.Image) else Image.fromarray(image).convert("RGB")
            buf = io.BytesIO()
            fmt = "JPEG" if str(output_format).upper() in ("JPEG", "JPG") else "PNG"
            pil_img.save(buf, format=fmt)
            mime = "image/jpeg" if fmt == "JPEG" else "image/png"
            return f"data:{mime};base64," + base64.b64encode(buf.getvalue()).decode("ascii")

        _st_img.image_to_url = _image_to_url
except Exception:
    pass

try:
    import cv2
    HAS_CV2 = True
except Exception:
    cv2 = None
    HAS_CV2 = False

try:
    from streamlit_drawable_canvas import st_canvas
    HAS_CANVAS = True
except Exception:
    st_canvas = None
    HAS_CANVAS = False

try:
    import mediapipe as mp
    HAS_MEDIAPIPE = hasattr(mp, "solutions") and hasattr(mp.solutions, "pose")
except Exception:
    mp = None
    HAS_MEDIAPIPE = False

try:
    from google import genai
    HAS_GENAI = True
except Exception:
    genai = None
    HAS_GENAI = False

MODEL_ID = "gemini-3.5-flash-lite"
DATA_DIR = Path(os.environ.get("AGBB_DATA_DIR", Path(__file__).resolve().parent / "data"))
DB_PATH = DATA_DIR / "agbb_pro_local.sqlite"
MAX_IMAGE_SIDE = 1280

CONTROLES_GARDIEN = [
    "Plongeon",
    "Prise de balle",
    "Appuis / Réaction",
    "1v1 / Fermeture",
    "Jeu au pied",
]

st.set_page_config(
    page_title="AGBB PRO AI — Contrôle Multi-Domaines",
    page_icon="⚽",
    layout="wide",
)


# ---------------------------------------------------------------------------
# BASE DE DONNÉES SQLITE (GARDIENS / SÉANCES / CLIPS)
# ---------------------------------------------------------------------------
def init_db() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS gardiens (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                nom TEXT NOT NULL UNIQUE,
                categorie TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS seances (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                gardien_id INTEGER NOT NULL,
                date_seance TEXT NOT NULL,
                atelier TEXT NOT NULL,
                source_video TEXT NOT NULL,
                note_educateur INTEGER NOT NULL,
                observations TEXT NOT NULL,
                FOREIGN KEY (gardien_id) REFERENCES gardiens(id) ON DELETE CASCADE
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS clips (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                seance_id INTEGER NOT NULL,
                type_analyse TEXT NOT NULL,
                tag_atelier TEXT NOT NULL,
                timestamps_sec TEXT NOT NULL,
                angle_genoux_moy REAL,
                symetrie_pct REAL,
                score_biomeca REAL,
                bilan_ia TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (seance_id) REFERENCES seances(id) ON DELETE CASCADE
            )
            """
        )
        conn.commit()


def upsert_gardien(nom: str, categorie: str = "Multi-domaines") -> int:
    init_db()
    clean_nom = (nom or "Gardien_1").strip()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO gardiens (nom, categorie, created_at)
            VALUES (?, ?, ?)
            ON CONFLICT(nom) DO UPDATE SET categorie = excluded.categorie
            """,
            (clean_nom, categorie, now),
        )
        row = conn.execute("SELECT id FROM gardiens WHERE nom = ?", (clean_nom,)).fetchone()
        conn.commit()
        return int(row[0])


def enregistrer_analyse_complete(
    gardien_nom: str,
    atelier: str,
    source_video: str,
    note_educateur: int,
    observations: str,
    type_analyse: str,
    timestamps_sec: str,
    metrics: dict,
    bilan_ia: str,
) -> None:
    gardien_id = upsert_gardien(gardien_nom, "Multi-domaines")
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.execute(
            """
            INSERT INTO seances (gardien_id, date_seance, atelier, source_video, note_educateur, observations)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (gardien_id, now, atelier, source_video, int(note_educateur), observations.strip()),
        )
        seance_id = int(cur.lastrowid)
        conn.execute(
            """
            INSERT INTO clips (
                seance_id, type_analyse, tag_atelier, timestamps_sec,
                angle_genoux_moy, symetrie_pct, score_biomeca, bilan_ia, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                seance_id,
                type_analyse,
                atelier,
                timestamps_sec,
                metrics.get("angle_moy"),
                metrics.get("symetrie_pct"),
                metrics.get("score_biomeca"),
                bilan_ia.strip(),
                now,
            ),
        )
        conn.commit()


def lister_gardiens() -> list[str]:
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute("SELECT nom FROM gardiens ORDER BY nom ASC").fetchall()
        return [r[0] for r in rows]


def charger_historique(gardien_filtre: str = "Tous", recherche: str = "") -> list[dict]:
    init_db()
    sql = """
        SELECT
            c.id AS clip_id,
            c.created_at,
            g.nom AS gardien,
            g.categorie,
            s.atelier,
            s.source_video,
            s.note_educateur,
            s.observations,
            c.type_analyse,
            c.timestamps_sec,
            c.angle_genoux_moy,
            c.symetrie_pct,
            c.score_biomeca,
            c.bilan_ia
        FROM clips c
        JOIN seances s ON c.seance_id = s.id
        JOIN gardiens g ON s.gardien_id = g.id
        WHERE 1=1
    """
    params: list[object] = []
    if gardien_filtre and gardien_filtre != "Tous":
        sql += " AND g.nom = ?"
        params.append(gardien_filtre)
    if recherche.strip():
        sql += " AND (g.nom LIKE ? OR s.atelier LIKE ? OR s.observations LIKE ? OR c.bilan_ia LIKE ?)"
        pat = f"%{recherche.strip()}%"
        params.extend([pat, pat, pat, pat])
    sql += " ORDER BY c.id DESC"
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute(sql, params).fetchall()]


def supprimer_clip(clip_id: int) -> None:
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DELETE FROM clips WHERE id = ?", (int(clip_id),))
        conn.commit()


# ---------------------------------------------------------------------------
# PRÉ-TRAITEMENT VIDÉO & BIOMÉCANIQUE MULTI-DOMAINES
# ---------------------------------------------------------------------------
def normaliser_video_local(src_path: str) -> str:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return src_path
    out_tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    out_path = out_tmp.name
    out_tmp.close()
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        src_path,
        "-vf",
        "fps=30,scale='min(1280,iw)':-2",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "23",
        "-an",
        out_path,
    ]
    try:
        res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=90)
        if res.returncode == 0 and Path(out_path).exists() and Path(out_path).stat().st_size > 0:
            return out_path
    except Exception:
        pass
    try:
        os.remove(out_path)
    except OSError:
        pass
    return src_path


def get_video_meta(video_path: str) -> tuple[int, float]:
    if not HAS_CV2 or cv2 is None:
        return 1, 30.0
    cap = cv2.VideoCapture(video_path)
    try:
        total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 1.0 or fps > 240.0:
            fps = 30.0
        return total, fps
    finally:
        cap.release()


def extract_frame(video_path: str, frame_idx: int) -> Image.Image | None:
    if not HAS_CV2 or cv2 is None:
        return None
    cap = cv2.VideoCapture(video_path)
    try:
        total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
        safe = max(0, min(frame_idx, total - 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, safe)
        ok, frame = cap.read()
        if not ok or frame is None:
            return None
        return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()


def _angle_3pts(a, b, c) -> float:
    ba = np.array([a.x - b.x, a.y - b.y], dtype=np.float64)
    bc = np.array([c.x - b.x, c.y - b.y], dtype=np.float64)
    denom = (np.linalg.norm(ba) * np.linalg.norm(bc)) + 1e-8
    cos_val = float(np.clip(np.dot(ba, bc) / denom, -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_val)))


def analyser_biomecanique_image(img: Image.Image) -> tuple[Image.Image, dict]:
    """Calcule angles genoux, alignement des mains, symétrie d'appuis et score."""
    rgb = np.array(img.convert("RGB"))
    metrics = {
        "detecte": False,
        "angle_g": None,
        "angle_d": None,
        "angle_moy": None,
        "symetrie_pct": None,
        "score_biomeca": None,
        "alignement_mains_pct": None,
    }
    if not HAS_MEDIAPIPE or mp is None:
        return img.convert("RGB"), metrics

    pose = mp.solutions.pose.Pose(
        static_image_mode=True,
        model_complexity=1,
        min_detection_confidence=0.5,
    )
    try:
        res = pose.process(rgb)
    finally:
        pose.close()

    if not res.pose_landmarks:
        return img.convert("RGB"), metrics

    lm = res.pose_landmarks.landmark
    mp_draw = mp.solutions.drawing_utils
    mp_pose = mp.solutions.pose
    annotated = rgb.copy()
    mp_draw.draw_landmarks(annotated, res.pose_landmarks, mp_pose.POSE_CONNECTIONS)

    angle_g = _angle_3pts(lm[23], lm[25], lm[27])
    angle_d = _angle_3pts(lm[24], lm[26], lm[28])
    angle_moy = round((angle_g + angle_d) / 2.0, 1)

    ecart_hanches_y = abs(lm[23].y - lm[24].y)
    symetrie_pct = round(max(0.0, min(100.0, (1.0 - ecart_hanches_y * 4.0) * 100.0)), 1)

    ecart_mains = float(np.hypot(lm[15].x - lm[16].x, lm[15].y - lm[16].y))
    align_mains = round(max(0.0, min(100.0, (1.0 - ecart_mains * 2.5) * 100.0)), 1)

    ecart_cible = abs(angle_moy - 135.0)
    score_flex = max(0.0, 100.0 - ecart_cible * 1.6)
    score_biomeca = round(0.65 * score_flex + 0.35 * symetrie_pct, 1)

    metrics = {
        "detecte": True,
        "angle_g": round(angle_g, 1),
        "angle_d": round(angle_d, 1),
        "angle_moy": angle_moy,
        "symetrie_pct": symetrie_pct,
        "score_biomeca": score_biomeca,
        "alignement_mains_pct": align_mains,
    }
    return Image.fromarray(annotated), metrics


def evaluer_controles_multi_domaines(metrics: dict) -> list[dict]:
    """Évalue automatiquement tous les domaines techniques du gardien."""
    if not metrics.get("detecte"):
        return [
            {"Domaine": d, "Statut": "N/A", "Indicateur": "Squelette non visible sur cette frame"}
            for d in CONTROLES_GARDIEN
        ]

    am = metrics.get("angle_moy")
    sym = metrics.get("symetrie_pct")
    mains = metrics.get("alignement_mains_pct")

    return [
        {
            "Domaine": "Plongeon",
            "Statut": "OK" if (am is not None and 105.0 <= am <= 155.0) else "À surveiller",
            "Indicateur": f"Flexion genoux moy. {am}°",
        },
        {
            "Domaine": "Prise de balle",
            "Statut": "OK" if (mains is not None and mains >= 60.0) else "À surveiller",
            "Indicateur": f"Proximité/alignement mains {mains}%",
        },
        {
            "Domaine": "Appuis / Réaction",
            "Statut": "OK" if (sym is not None and sym >= 75.0) else "À surveiller",
            "Indicateur": f"Symétrie bassin {sym}%",
        },
        {
            "Domaine": "1v1 / Fermeture",
            "Statut": "OK" if (am is not None and sym is not None and am <= 145.0 and sym >= 65.0) else "À surveiller",
            "Indicateur": f"Genoux {am}° • Symétrie {sym}%",
        },
        {
            "Domaine": "Jeu au pied",
            "Statut": "OK" if (sym is not None and sym >= 70.0) else "À surveiller",
            "Indicateur": f"Stabilité bassin {sym}%",
        },
    ]


def formater_controles_texte(controles: list[dict]) -> str:
    return " | ".join(f"{c['Domaine']}: {c['Statut']} ({c['Indicateur']})" for c in controles)


def detecter_frame_flexion_max(video_path: str, sample_step: int = 3) -> int:
    if not HAS_MEDIAPIPE or mp is None or not HAS_CV2 or cv2 is None:
        total, _ = get_video_meta(video_path)
        return int(total * 0.4)

    cap = cv2.VideoCapture(video_path)
    pose = mp.solutions.pose.Pose(static_image_mode=True, model_complexity=0, min_detection_confidence=0.5)
    best_frame = 0
    min_angle = 999.0
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if idx % sample_step == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = pose.process(rgb)
                if res.pose_landmarks:
                    lm = res.pose_landmarks.landmark
                    ang = (_angle_3pts(lm[23], lm[25], lm[27]) + _angle_3pts(lm[24], lm[26], lm[28])) / 2.0
                    if ang < min_angle:
                        min_angle = ang
                        best_frame = idx
            idx += 1
    finally:
        pose.close()
        cap.release()
    return best_frame


# ---------------------------------------------------------------------------
# ANNOTATION & SYNTHÈSE GEMINI
# ---------------------------------------------------------------------------
def prepare_image_for_gemini(img: Image.Image) -> Image.Image:
    rgb = img.convert("RGB")
    w, h = rgb.size
    longest = max(w, h)
    if longest > MAX_IMAGE_SIDE:
        scale = MAX_IMAGE_SIDE / float(longest)
        rgb = rgb.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
    return rgb


def merge_canvas_with_image(base_img: Image.Image, canvas_result) -> Image.Image:
    base_rgba = base_img.convert("RGBA")
    if canvas_result is not None and getattr(canvas_result, "image_data", None) is not None:
        arr = np.clip(canvas_result.image_data, 0, 255).astype(np.uint8)
        overlay = Image.fromarray(arr, mode="RGBA").resize(base_rgba.size, Image.Resampling.LANCZOS)
        return prepare_image_for_gemini(Image.alpha_composite(base_rgba, overlay))
    return prepare_image_for_gemini(base_rgba)


def render_annotator(base_img: Image.Image, prefix: str, height: int = 360):
    if not HAS_CANVAS or st_canvas is None:
        st.image(base_img, use_container_width=True)
        return None
    c1, c2, c3 = st.columns(3)
    with c1:
        mode = st.selectbox("Outil", ["line", "freedraw", "rect", "circle"], key=f"{prefix}_tool")
    with c2:
        color = st.color_picker("Couleur", "#00FF66", key=f"{prefix}_color")
    with c3:
        width = st.slider("Épaisseur", 1, 10, 3, key=f"{prefix}_w")
    try:
        return st_canvas(
            fill_color="rgba(0, 255, 102, 0.15)",
            stroke_width=width,
            stroke_color=color,
            background_image=base_img,
            update_streamlit=True,
            height=height,
            drawing_mode=mode,
            key=f"{prefix}_canvas",
        )
    except Exception:
        st.image(base_img, use_container_width=True)
        return None


def generer_synthese_ia(api_key: str, contexte: str, metrics: dict, controles: list[dict], images: list[Image.Image]) -> str:
    if not HAS_GENAI or genai is None:
        raise RuntimeError("Le paquet `google-genai` n'est pas installé.")
    client = genai.Client(api_key=api_key.strip())
    metrics_txt = (
        f"Angle genoux moyen={metrics.get('angle_moy')}°, "
        f"Gauche={metrics.get('angle_g')}°, Droite={metrics.get('angle_d')}°, "
        f"Mains={metrics.get('alignement_mains_pct')}%, "
        f"Symétrie bassin={metrics.get('symetrie_pct')}%, Score bioméca={metrics.get('score_biomeca')}/100."
        if metrics.get("detecte")
        else "Squelette non détecté sur l'image (analyse visuelle uniquement)."
    )
    ctrl_txt = formater_controles_texte(controles)
    prompt = (
        "Tu es entraîneur analyste gardien de but (Académie AGBB). "
        "Règle stricte : n'invente aucun chiffre absent des mesures fournies.\n"
        f"Contexte : {contexte}\n"
        f"Mesures objectives : {metrics_txt}\n"
        f"Contrôles multi-domaines : {ctrl_txt}\n"
        "Rédige un débriefing court couvrant Plongeon, Prise de balle, Appuis, 1v1 et Jeu au pied :\n"
        "1. Point fort\n2. Priorité technique (1 seule)\n3. Exercice correctif (durée & consigne)."
    )
    resp = client.models.generate_content(
        model=MODEL_ID,
        contents=[prompt, *[prepare_image_for_gemini(im) for im in images]],
    )
    text = (getattr(resp, "text", None) or "").strip()
    if not text:
        raise RuntimeError("Réponse vide de Gemini.")
    return text


def construire_rapport_html(gardien: str, records: list[dict]) -> str:
    g_esc = html.escape(gardien)
    lignes = "\n".join(
        f"<tr><td>{html.escape(str(r['created_at']))}</td><td>{html.escape(str(r['atelier']))}</td>"
        f"<td>{html.escape(str(r['type_analyse']))}</td><td>{html.escape(str(r['timestamps_sec']))}</td>"
        f"<td>{r['angle_genoux_moy'] or '-'}°</td><td>{r['score_biomeca'] or '-'}</td><td>{r['note_educateur']}/10</td>"
        f"<td><pre style='white-space:pre-wrap;margin:0;font-family:inherit;'>{html.escape(str(r['bilan_ia']))}</pre></td></tr>"
        for r in records
    )
    return f"""<!DOCTYPE html><html lang="fr"><head><meta charset="utf-8">
    <title>Rapport AGBB — {g_esc}</title>
    <style>body{{font-family:Arial,sans-serif;margin:24px;color:#111}}table{{width:100%;border-collapse:collapse}}
    th,td{{border:1px solid #ccc;padding:8px;vertical-align:top;font-size:12px}}th{{background:#0B1F3F;color:#fff}}</style>
    </head><body><h1>AGBB PRO AI — Fiche Suivi : {g_esc}</h1>
    <p>Généré le {datetime.now().strftime('%d/%m/%Y %H:%M')} • Total bilans : {len(records)}</p>
    <table><thead><tr><th>Date</th><th>Périmètre</th><th>Type</th><th>Temps</th><th>Genoux</th><th>Score</th><th>Note</th><th>Débriefing</th></tr></thead>
    <tbody>{lignes}</tbody></table></body></html>"""


# ---------------------------------------------------------------------------
# INTERFACE STREAMLIT
# ---------------------------------------------------------------------------
init_db()
st.title("⚽ AGBB PRO AI — Contrôle Complet Multi-Domaines")

if not HAS_CV2:
    st.warning("OpenCV (`cv2`) est indisponible dans cet environnement (vérifie `packages.txt` sur Cloud).")

with st.sidebar:
    st.header("Fiche Gardien & Séance")
    gardien_nom = st.text_input("Nom du gardien", value="Gardien_1")
    st.caption("Contrôle automatique : Plongeon • Prise de balle • Appuis • 1v1 • Jeu au pied")
    note_educateur = st.slider("Note éducateur (/10)", 1, 10, 7)
    observations = st.text_area("Notes terrain", placeholder="Ex. : retard d'appuis sur frappe croisée...")

    st.divider()
    st.header("Option IA Gemini")
    use_gemini = st.checkbox("Activer la synthèse Gemini", value=False)
    api_key = ""
    if use_gemini:
        secret_key = ""
        try:
            secret_key = str(st.secrets.get("GEMINI_API_KEY", "")).strip()
        except Exception:
            pass
        api_key = os.environ.get("GEMINI_API_KEY", "").strip() or secret_key or st.text_input("Clé API Gemini", type="password")

    st.caption(f"SQLite : `{DB_PATH}`")
    st.caption(f"MediaPipe : {'OK' if HAS_MEDIAPIPE else 'Indisponible'} • ffmpeg : {'OK' if shutil.which('ffmpeg') else 'Optionnel'}")

uploaded = st.file_uploader("Importer une vidéo (MP4, MOV, AVI)", type=["mp4", "mov", "avi"])

raw_path: str | None = None
norm_path: str | None = None
total_frames, fps = 1, 30.0
max_frame = 0

if uploaded is not None:
    suffix = Path(uploaded.name).suffix or ".mp4"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    try:
        tmp.write(uploaded.getvalue())
        tmp.flush()
        raw_path = tmp.name
    finally:
        tmp.close()

    norm_path = normaliser_video_local(raw_path)
    total_frames, fps = get_video_meta(norm_path)
    max_frame = max(0, total_frames - 1)

tab1, tab2, tab3 = st.tabs(["📌 Analyse Multi-Domaines", "📊 Comparatif A/B", "📈 Dossier Gardiens & Export"])

try:
    with tab1:
        if not norm_path:
            st.info("Importe une vidéo pour démarrer le contrôle multi-domaines.")
        elif not HAS_CV2:
            st.error("Extraction d'images impossible sans OpenCV (`cv2`).")
        else:
            c_left, c_right = st.columns([1, 1])
            with c_left:
                st.video(norm_path)
                if max_frame <= 0:
                    st.warning("Impossible de lire plusieurs frames sur cette vidéo (frame 0 utilisée).")
                    frame_sel = 0
                else:
                    if st.button("🎯 Détecter automatiquement la flexion max", key="auto_flex_btn"):
                        with st.spinner("Scan MediaPipe en cours..."):
                            st.session_state["suggested_frame"] = detecter_frame_flexion_max(norm_path)
                    default_f = int(st.session_state.get("suggested_frame", int(max_frame * 0.4)))
                    default_f = max(0, min(default_f, max_frame))
                    frame_sel = st.slider("Frame cible", 0, max_frame, default_f, key="t1_frame")
                st.caption(f"Instant : {frame_sel / fps:.2f}s / {total_frames / fps:.2f}s")

            with c_right:
                frame_img = extract_frame(norm_path, frame_sel)
                if frame_img is None:
                    st.warning("Impossible d'extraire cette image.")
                else:
                    skel_img, metrics = analyser_biomecanique_image(frame_img)
                    controles = evaluer_controles_multi_domaines(metrics)

                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Genoux", f"{metrics['angle_moy']}°" if metrics["angle_moy"] else "N/A")
                    m2.metric("Mains", f"{metrics['alignement_mains_pct']}%" if metrics["alignement_mains_pct"] is not None else "N/A")
                    m3.metric("Symétrie", f"{metrics['symetrie_pct']}%" if metrics["symetrie_pct"] is not None else "N/A")
                    m4.metric("Score", f"{metrics['score_biomeca']}/100" if metrics["score_biomeca"] is not None else "N/A")

                    st.dataframe(controles, use_container_width=True, hide_index=True)

                    show_skel = st.checkbox("Afficher le squelette MediaPipe sur le canevas", value=metrics["detecte"])
                    base_for_canvas = skel_img if show_skel else frame_img
                    canvas_res = render_annotator(base_for_canvas, "t1", height=350)

                    if st.button("💾 Enregistrer le contrôle complet", type="primary", key="save_t1"):
                        merged = merge_canvas_with_image(base_for_canvas, canvas_res)
                        bilan_txt = formater_controles_texte(controles)
                        if use_gemini:
                            if not api_key:
                                st.error("Clé API Gemini manquante.")
                                st.stop()
                            with st.spinner("Synthèse Gemini en cours..."):
                                ctx = f"{gardien_nom}, contrôle complet, vidéo {uploaded.name} @ {frame_sel/fps:.2f}s, note {note_educateur}/10, obs: {observations}"
                                bilan_txt = generer_synthese_ia(api_key, ctx, metrics, controles, [merged])

                        enregistrer_analyse_complete(
                            gardien_nom=gardien_nom,
                            atelier="Tous domaines",
                            source_video=uploaded.name,
                            note_educateur=note_educateur,
                            observations=observations,
                            type_analyse="Contrôle multi-domaines",
                            timestamps_sec=f"{frame_sel / fps:.2f}s",
                            metrics=metrics,
                            bilan_ia=bilan_txt,
                        )
                        st.success("Contrôle enregistré dans SQLite.")
                        st.markdown(bilan_txt)

    with tab2:
        if not norm_path:
            st.info("Importe une vidéo pour comparer deux instants clés.")
        elif not HAS_CV2:
            st.error("Extraction d'images impossible sans OpenCV (`cv2`).")
        elif max_frame <= 0:
            st.warning("Cette vidéo ne contient qu'une seule frame exploitable pour le comparatif A/B.")
        else:
            ca, cb = st.columns(2)
            with ca:
                fa = st.slider("Frame A (Début)", 0, max_frame, int(max_frame * 0.2), key="fa")
            with cb:
                fb = st.slider("Frame B (Impact)", 0, max_frame, int(max_frame * 0.6), key="fb")

            img_a = extract_frame(norm_path, fa)
            img_b = extract_frame(norm_path, fb)
            if img_a and img_b:
                sk_a, met_a = analyser_biomecanique_image(img_a)
                sk_b, met_b = analyser_biomecanique_image(img_b)
                lcol, rcol = st.columns(2)
                with lcol:
                    st.caption(f"A ({fa/fps:.2f}s) • Genoux: {met_a['angle_moy']}°")
                    res_a = render_annotator(sk_a, "ca", height=320)
                with rcol:
                    st.caption(f"B ({fb/fps:.2f}s) • Genoux: {met_b['angle_moy']}°")
                    res_b = render_annotator(sk_b, "cb", height=320)

                if st.button("💾 Enregistrer le comparatif A/B", type="primary", key="save_t2"):
                    ann_a = merge_canvas_with_image(sk_a, res_a)
                    ann_b = merge_canvas_with_image(sk_b, res_b)
                    avg_metrics = {
                        "detecte": met_a["detecte"] or met_b["detecte"],
                        "angle_g": met_a["angle_g"],
                        "angle_d": met_b["angle_d"],
                        "angle_moy": round(((met_a["angle_moy"] or 0) + (met_b["angle_moy"] or 0)) / 2, 1)
                        if (met_a["angle_moy"] and met_b["angle_moy"])
                        else (met_a["angle_moy"] or met_b["angle_moy"]),
                        "symetrie_pct": met_b["symetrie_pct"] or met_a["symetrie_pct"],
                        "score_biomeca": met_b["score_biomeca"] or met_a["score_biomeca"],
                        "alignement_mains_pct": met_b["alignement_mains_pct"] or met_a

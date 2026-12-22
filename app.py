import csv
import io
import os
import tempfile
from datetime import datetime

import cv2
import numpy as np
import streamlit as st
from google import genai
from PIL import Image
from streamlit_drawable_canvas import st_canvas

MODEL_ID = "gemini-3.5-flash-lite"

st.set_page_config(
    page_title="AGBB PRO AI - Analyse Vidéo & Suivi Gardiens",
    page_icon="⚽",
    layout="wide",
)

if "suivi_gardiens" not in st.session_state:
    st.session_state.suivi_gardiens = []

st.title("⚽ AGBB PRO AI — Analyse Vidéo & Suivi Gardiens")

# Barre latérale : clé API + fiche gardien
st.sidebar.header("⚙️ Configuration & Gardien")
api_key = os.environ.get("GEMINI_API_KEY") or st.sidebar.text_input(
    "Clé API Google Gemini :", type="password"
)
gardien_nom = st.sidebar.text_input("Nom du gardien", value="Gardien_1")
categorie_gk = st.sidebar.selectbox(
    "Catégorie",
    ["U11 / U13", "U15 / U17", "U18 / Seniors", "Élite"],
)
note_educateur = st.sidebar.text_area(
    "Notes éducateur (optionnel)",
    placeholder="Ex. : appuis un peu larges, manque de poussée sur le côté fort...",
)


def merge_canvas_with_image(base_img: Image.Image, canvas_result) -> Image.Image:
    """Superpose le tracé du canevas sur l'image d'origine pour l'envoyer à l'IA."""
    base_rgba = base_img.convert("RGBA")
    if canvas_result is not None and canvas_result.image_data is not None:
        overlay_arr = np.clip(canvas_result.image_data, 0, 255).astype(np.uint8)
        overlay_img = Image.fromarray(overlay_arr, mode="RGBA").resize(
            base_rgba.size, Image.Resampling.LANCZOS
        )
        return Image.alpha_composite(base_rgba, overlay_img).convert("RGB")
    return base_rgba.convert("RGB")


def enregistrer_bilan(type_analyse: str, resume_ia: str) -> None:
    st.session_state.suivi_gardiens.insert(
        0,
        {
            "Date": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "Gardien": gardien_nom.strip() or "Gardien_1",
            "Catégorie": categorie_gk,
            "Type": type_analyse,
            "Notes éducateur": note_educateur.strip(),
            "Bilan IA": resume_ia.strip(),
        },
    )


uploaded_file = st.file_uploader(
    "Importer une vidéo de gardien de but", type=["mp4", "mov", "avi"]
)

if uploaded_file is not None:
    suffix = os.path.splitext(uploaded_file.name)[1] or ".mp4"
    tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    try:
        tmp_file.write(uploaded_file.read())
        tmp_file.flush()
        video_path = tmp_file.name
        tmp_file.close()

        cap = cv2.VideoCapture(video_path)
        total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        fps = max(1.0, float(cap.get(cv2.CAP_PROP_FPS) or 25.0))
        max_frame = total_frames - 1

        def get_frame(frame_num: int):
            safe_idx = max(0, min(frame_num, max_frame))
            cap.set(cv2.CAP_PROP_POS_FRAMES, safe_idx)
            ret, frame = cap.read()
            if ret:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                return Image.fromarray(frame_rgb)
            return None

        tab1, tab2, tab3 = st.tabs(
            [
                "📌 Analyse Unique",
                "📊 Mode Comparatif Côte à Côte",
                "📈 Suivi Gardiens",
            ]
        )

        # ---------------------------------------------------------
        # ONGLET 1 : ANALYSE UNIQUE
        # ---------------------------------------------------------
        with tab1:
            col1, col2 = st.columns([1, 1])

            with col1:
                st.subheader("🎥 Lecture de la vidéo")
                st.video(video_path)

                st.subheader("⏱️ Sélection des instants clés")
                frame_1 = st.slider(
                    "Moment 1 (Position initiale)", 0, max_frame, 0, key="t1_f1"
                )
                frame_2 = st.slider(
                    "Moment 2 (Impulsion / Poussée)",
                    0,
                    max_frame,
                    int(max_frame * 0.3),
                    key="t1_f2",
                )
                frame_3 = st.slider(
                    "Moment 3 (Prise de balle / Impact)",
                    0,
                    max_frame,
                    int(max_frame * 0.6),
                    key="t1_f3",
                )

            with col2:
                st.subheader("🎨 Annotation & Analyse IA")
                selected_frame = st.radio(
                    "Sélectionner l'image à analyser :",
                    [
                        f"Moment 1 ({frame_1 / fps:.2f}s)",
                        f"Moment 2 ({frame_2 / fps:.2f}s)",
                        f"Moment 3 ({frame_3 / fps:.2f}s)",
                    ],
                    key="t1_radio",
                )

                if "Moment 1" in selected_frame:
                    target_frame = frame_1
                elif "Moment 2" in selected_frame:
                    target_frame = frame_2
                else:
                    target_frame = frame_3

                img_single = get_frame(target_frame)
                canvas_single = None

                if img_single:
                    drawing_mode_1 = st.selectbox(
                        "Outil de dessin :",
                        ["line", "freedraw", "rect", "circle"],
                        key="t1_tool",
                    )
                    stroke_color_1 = st.color_picker(
                        "Couleur du tracé :", "#FF0000", key="t1_color"
                    )
                    stroke_width_1 = st.slider(
                        "Épaisseur du trait :", 1, 10, 3, key="t1_width"
                    )

                    canvas_single = st_canvas(
                        fill_color="rgba(255, 165, 0, 0.25)",
                        stroke_width=stroke_width_1,
                        stroke_color=stroke_color_1,
                        background_image=img_single,
                        update_streamlit=True,
                        height=400,
                        drawing_mode=drawing_mode_1,
                        key="canvas_single",
                    )

                st.markdown("---")
                if st.button("🔍 Analyser cette posture avec Gemini", key="t1_btn"):
                    if not api_key:
                        st.error("Clé API introuvable. Indiquez-la dans la barre latérale.")
                    elif not img_single:
                        st.error("Impossible d'extraire l'image sélectionnée.")
                    else:
                        with st.spinner("Analyse de la posture en cours..."):
                            try:
                                annotated_img = merge_canvas_with_image(
                                    img_single, canvas_single
                                )
                                client = genai.Client(api_key=api_key)
                                prompt = (
                                    f"Tu es un entraîneur des gardiens de but (Académie AGBB). "
                                    f"Gardien : {gardien_nom} ({categorie_gk}). "
                                    f"Notes éducateur : {note_educateur or 'Aucune'}. "
                                    "Analyse cette image arrêtée (en tenant compte des tracés éventuels) "
                                    "en 4 points concis :\n"
                                    "1. Posture globale & alignement.\n"
                                    "2. Appuis & orientation des jambes.\n"
                                    "3. Mains & préparation à l'intervention.\n"
                                    "4. Conseil prioritaire pour la prochaine séance."
                                )
                                response = client.models.generate_content(
                                    model=MODEL_ID,
                                    contents=[prompt, annotated_img],
                                )
                                bilan = response.text or "Réponse vide."
                                st.markdown("### 📋 Retour de l'IA :")
                                st.info(bilan)
                                enregistrer_bilan("Analyse Unique", bilan)
                                st.success("Bilan ajouté à l'onglet Suivi Gardiens.")
                            except Exception as e:
                                st.error(f"Erreur lors de l'analyse : {e}")

        # ---------------------------------------------------------
        # ONGLET 2 : MODE COMPARATIF CÔTE À CÔTE
        # ---------------------------------------------------------
        with tab2:
            st.subheader("🎥 Sélection des deux moments à comparer")
            st.video(video_path)

            col_s1, col_s2 = st.columns(2)
            with col_s1:
                frame_a_idx = st.slider(
                    "Moment A (Préparation)",
                    0,
                    max_frame,
                    int(max_frame * 0.2),
                    key="t2_fa",
                )
            with col_s2:
                frame_b_idx = st.slider(
                    "Moment B (Extension / Impact)",
                    0,
                    max_frame,
                    int(max_frame * 0.6),
                    key="t2_fb",
                )

            st.markdown("---")
            col_opt1, col_opt2, col_opt3 = st.columns(3)
            with col_opt1:
                drawing_mode_2 = st.selectbox(
                    "Outil de dessin :",
                    ["line", "freedraw", "rect", "circle"],
                    key="t2_tool",
                )
            with col_opt2:
                stroke_color_2 = st.color_picker(
                    "Couleur du tracé :", "#FF0000", key="t2_color"
                )
            with col_opt3:
                stroke_width_2 = st.slider(
                    "Épaisseur du trait :", 1, 10, 3, key="t2_width"
                )

            img_a = get_frame(frame_a_idx)
            img_b = get_frame(frame_b_idx)
            canvas_a = None
            canvas_b = None

            col_left, col_right = st.columns(2)
            with col_left:
                st.markdown(f"### 📍 Moment A ({frame_a_idx / fps:.2f}s)")
                if img_a:
                    canvas_a = st_canvas(
                        fill_color="rgba(255, 165, 0, 0.25)",
                        stroke_width=stroke_width_2,
                        stroke_color=stroke_color_2,
                        background_image=img_a,
                        update_streamlit=True,
                        height=350,
                        drawing_mode=drawing_mode_2,
                        key="canvas_a",
                    )

            with col_right:
                st.markdown(f"### 📍 Moment B ({frame_b_idx / fps:.2f}s)")
                if img_b:
                    canvas_b = st_canvas(
                        fill_color="rgba(255, 165, 0, 0.25)",
                        stroke_width=stroke_width_2,
                        stroke_color=stroke_color_2,
                        background_image=img_b,
                        update_streamlit=True,
                        height=350,
                        drawing_mode=drawing_mode_2,
                        key="canvas_b",
                    )

            st.markdown("---")
            if st.button("🔍 Comparer les 2 postures avec l'IA", key="t2_btn"):
                if not api_key:
                    st.error("Clé API introuvable. Indiquez-la dans la barre latérale.")
                elif img_a and img_b:
                    with st.spinner("Analyse comparative en cours..."):
                        try:
                            annot_a = merge_canvas_with_image(img_a, canvas_a)
                            annot_b = merge_canvas_with_image(img_b, canvas_b)
                            client = genai.Client(api_key=api_key)
                            prompt = (
                                f"Tu es un entraîneur des gardiens de but (Académie AGBB). "
                                f"Gardien : {gardien_nom} ({categorie_gk}). "
                                f"Notes éducateur : {note_educateur or 'Aucune'}. "
                                "Compare Image A (début) et Image B (impact/extension) en 3 axes :\n"
                                "1. Transfert de masse & appuis.\n"
                                "2. Haut du corps & mains.\n"
                                "3. Axe d'amélioration prioritaire."
                            )
                            response = client.models.generate_content(
                                model=MODEL_ID,
                                contents=[prompt, annot_a, annot_b],
                            )
                            bilan = response.text or "Réponse vide."
                            st.markdown("### 📋 Bilan de l'IA :")
                            st.info(bilan)
                            enregistrer_bilan("Comparatif A/B", bilan)
                            st.success("Bilan ajouté à l'onglet Suivi Gardiens.")
                        except Exception as e:
                            st.error(f"Erreur lors de l'analyse : {e}")

        # ---------------------------------------------------------
        # ONGLET 3 : SUIVI DES GARDIENS
        # ---------------------------------------------------------
        with tab3:
            st.subheader("📈 Historique de la session")
            records = st.session_state.suivi_gardiens
            if not records:
                st.info("Aucun bilan enregistré pour l'instant.")
            else:
                st.dataframe(records, use_container_width=True)

                buf = io.StringIO()
                writer = csv.DictWriter(buf, fieldnames=list(records[0].keys()))
                writer.writeheader()
                writer.writerows(records)
                st.download_button(
                    "📥 Exporter le suivi (CSV)",
                    data=buf.getvalue().encode("utf-8-sig"),
                    file_name=f"suivi_gardiens_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                    mime="text/csv",
                )

        cap.release()
    finally:
        if os.path.exists(video_path):
            try:
                os.remove(video_path)
            except OSError:
                pass

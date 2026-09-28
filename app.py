import os
import tempfile
import cv2
import streamlit as st
from PIL import Image
from streamlit_drawable_canvas import st_canvas
from google import genai

# Configuration de la page Streamlit
st.set_page_config(
    page_title="Analyse Posture Gardien",
    page_icon="⚽",
    layout="wide"
)

st.title("⚽ Analyse Vidéo & Posture Gardien (avec IA)")

# Récupération de la clé API
api_key = os.environ.get("GEMINI_API_KEY")

if not api_key:
    st.sidebar.header("⚙️ Configuration")
    api_key = st.sidebar.text_input("Clé API Google Gemini :", type="password")

# Chargement du fichier vidéo
uploaded_file = st.file_uploader("Importer une vidéo de gardien de but", type=["mp4", "mov", "avi"])

if uploaded_file is not None:
    # Sauvegarde temporaire du fichier vidéo
    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(uploaded_file.read())
    video_path = tfile.name

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = max(1, cap.get(cv2.CAP_PROP_FPS))

    # Fonction pour extraire une frame spécifique
    def get_frame(frame_num):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        ret, frame = cap.read()
        if ret:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            return Image.fromarray(frame_rgb)
        return None

    # Navigation par onglets
    tab1, tab2 = st.tabs(["📌 Analyse Unique", "📊 Mode Comparatif Côte à Côte"])

    # ---------------------------------------------------------
    # ONGLET 1 : ANALYSE D'UNE SEULE IMAGE
    # ---------------------------------------------------------
    with tab1:
        col1, col2 = st.columns([1, 1])

        with col1:
            st.subheader("🎥 Lecture de la vidéo")
            st.video(video_path)

            st.subheader("⏱️ Sélection des instants clés")
            frame_1 = st.slider("Moment 1 (ex: Position initiale)", 0, total_frames - 1, 0, key="t1_f1")
            frame_2 = st.slider("Moment 2 (ex: Impulsion / Poussée)", 0, total_frames - 1, int(total_frames * 0.3), key="t1_f2")
            frame_3 = st.slider("Moment 3 (ex: Prise de balle / Impact)", 0, total_frames - 1, int(total_frames * 0.6), key="t1_f3")

        with col2:
            st.subheader("🎨 Annotation & Analyse IA")

            selected_frame = st.radio(
                "Sélectionner l'image à analyser :", 
                [
                    f"Moment 1 ({frame_1/fps:.2f}s)", 
                    f"Moment 2 ({frame_2/fps:.2f}s)", 
                    f"Moment 3 ({frame_3/fps:.2f}s)"
                ], 
                key="t1_radio"
            )

            if "Moment 1" in selected_frame:
                target_frame = frame_1
            elif "Moment 2" in selected_frame:
                target_frame = frame_2
            else:
                target_frame = frame_3

            img_single = get_frame(target_frame)

            if img_single:
                drawing_mode_1 = st.selectbox("Outil de dessin :", ["line", "freedraw", "rect", "circle"], key="t1_tool")
                stroke_color_1 = st.color_picker("Couleur du tracé :", "#FF0000", key="t1_color")
                stroke_width_1 = st.slider("Épaisseur du trait :", 1, 10, 3, key="t1_width")

                st_canvas(
                    fill_color="rgba(255, 165, 0, 0.3)",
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
                    else:
                        with st.spinner("Analyse de la posture en cours..."):
                            try:
                                client = genai.Client(api_key=api_key)
                                prompt = (
                                    "Tu es un entraîneur spécialisé des gardiens de but de football. "
                                    "Analyse cette image arrêtée d'un gardien de but en action. "
                                    "Évalue brièvement en 3 points clés :\n"
                                    "1. La posture globale et l'alignement du corps.\n"
                                    "2. Les appuis et l'orientation des pieds/jambes.\n"
                                    "3. La position des mains / la préparation à la prise de balle.\n"
                                    "Sois constructif, précis et donne un conseil d'amélioration rapide."
                                )
                                response = client.models.generate_content(
                                    model='gemini-2.5-flash',
                                    contents=[prompt, img_single]
                                )
                                st.markdown("### 📋 Retour de l'IA :")
                                st.info(response.text)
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
            frame_a_idx = st.slider("Moment A (ex: Préparation)", 0, total_frames - 1, int(total_frames * 0.2), key="t2_fa")
        with col_s2:
            frame_b_idx = st.slider("Moment B (ex: Extension / Impact)", 0, total_frames - 1, int(total_frames * 0.6), key="t2_fb")

        st.markdown("---")
        st.subheader("🎨 Outils de dessin")

        col_opt1, col_opt2, col_opt3 = st.columns(3)
        with col_opt1:
            drawing_mode_2 = st.selectbox("Outil de dessin :", ["line", "freedraw", "rect", "circle"], key="t2_tool")
        with col_opt2:
            stroke_color_2 = st.color_picker("Couleur du tracé :", "#FF0000", key="t2_color")
        with col_opt3:
            stroke_width_2 = st.slider("Épaisseur du trait :", 1, 10, 3, key="t2_width")

        img_a = get_frame(frame_a_idx)
        img_b = get_frame(frame_b_idx)

        col_left, col_right = st.columns(2)

        with col_left:
            st.markdown(f"### 📍 Moment A ({frame_a_idx/fps:.2f}s)")
            if img_a:
                st_canvas(
                    fill_color="rgba(255, 165, 0, 0.3)",
                    stroke_width=stroke_width_2,
                    stroke_color=stroke_color_2,
                    background_image=img_a,
                    update_streamlit=True,
                    height=350,
                    drawing_mode=drawing_mode_2,
                    key="canvas_a",
                )

        with col_right:
            st.markdown(f"### 📍 Moment B ({frame_b_idx/fps:.2f}s)")
            if img_b:
                st_canvas(
                    fill_color="rgba(255, 165, 0, 0.3)",
                    stroke_width=stroke_width_2,
                    stroke_color=stroke_color_2,
                    background_image=img_b,
                    update_streamlit=True,
                    height=350,
                    drawing_mode=drawing_mode_2,
                    key="canvas_b",
                )

        st.markdown("---")
        st.subheader("🤖 Analyse Comparative par Gemini")

        if st.button("🔍 Comparer les 2 postures avec l'IA", key="t2_btn"):
            if not api_key:
                st.error("Clé API introuvable. Indiquez-la dans la barre latérale.")
            elif img_a and img_b:
                with st.spinner("Analyse comparative des deux séquences en cours..."):
                    try:
                        client = genai.Client(api_key=api_key)
                        prompt = (
                            "Tu es un entraîneur professionnel spécialisé dans les gardiens de but. "
                            "Voici deux images successives tirées d'une séquence vidéo (Image A = début du geste, Image B = fin du geste/impact).\n"
                            "Réalise un comparatif fluide en 3 axes :\n"
                            "1. **Transfert de masse & Appuis :** Passage du Moment A au Moment B.\n"
                            "2. **Gestion du haut du corps & Mains :** Préparation puis fermeture de la prise de balle ou impulsion.\n"
                            "3. **Axe d'amélioration prioritaire :** Le point technique clé à corriger."
                        )
                        response = client.models.generate_content(
                            model='gemini-2.5-flash',
                            contents=[prompt, img_a, img_b]
                        )
                        st.markdown("### 📋 Bilan de l'IA :")
                        st.info(response.text)
                    except Exception as e:
                        st.error(f"Erreur lors de l'analyse : {e}")

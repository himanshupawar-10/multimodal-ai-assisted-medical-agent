import streamlit as st
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.service import process_text, process_image, process_audio

st.set_page_config(page_title="Multimodal AI assisted Medical Agent", layout="wide")
st.title("🩺 Multimodal AI assisted Medical Agent (Gemini + LangGraph)")

# Session state for last result
if "last_result" not in st.session_state:
    st.session_state.last_result = None

# --- LAYOUT: Two columns ---
left, right = st.columns([0.4, 0.6])

with left:
    st.subheader("💬 Input")

    # --- Text box ---
    text_input = st.text_input(
        "Type a message...",
        key="chat_input",
        label_visibility="collapsed",
        placeholder="Type a message..."
    )

    # --- Input row with buttons ---
    col1, col2, col3, col4 = st.columns([0.15,0.15,0.15,0.15])

    # 📎 Attachment button
    with col1:
        if st.button("📎", use_container_width=True):
            st.session_state.show_file_uploader = True

    if st.session_state.get("show_file_uploader", False):
        attachment = st.file_uploader(
            "Upload file", 
            type=["jpg","jpeg","png","pdf","wav","mp3","m4a"], 
            key="file"
        )
    else:
        attachment = None

    # 📷 Camera button
    with col2:
        if st.button("📷", use_container_width=True):
            st.session_state.show_camera = True

    if st.session_state.get("show_camera", False):
        camera_image = st.camera_input("Take a picture", key="camera")
    else:
        camera_image = None

    # 🎙️ Audio button
    with col3:
        if st.button("🎙️", use_container_width=True):
            st.session_state.show_audio = True

    if st.session_state.get("show_audio", False):
        try:
            from st_audiorec import st_audiorec
            audio_bytes = st_audiorec()
        except Exception:
            st.warning("`st_audiorec` not installed. Run `pip install streamlit-audiorec`.")
            audio_bytes = None
    else:
        audio_bytes = None

    # ➤ Send button
    with col4:
        send_clicked = st.button("➤", use_container_width=True)
    
    # --- Handle Input Processing ---
    if send_clicked:
        result = None
        if text_input:
            with st.spinner("Processing text..."):
                result = process_text(text_input)
        elif attachment:
            if "image" in attachment.type:
                with st.spinner("Processing image..."):
                    result = process_image(attachment.read())
            elif "audio" in attachment.type:
                with st.spinner("Processing audio..."):
                    result = process_audio(attachment.read(), attachment.type)
        elif camera_image:
            with st.spinner("Processing camera image..."):
                result = process_image(camera_image.read())
        elif audio_bytes:
            with st.spinner("Processing recorded audio..."):
                result = process_audio(audio_bytes, "audio/wav")

        if result:
            st.session_state.last_result = result
            st.success("✅ Processed!")

with right:
    st.subheader("📋 Output")
    if st.session_state.last_result:
        result = st.session_state.last_result
        st.markdown("### 🔍 Extracted Data")
        st.json(result.extraction.model_dump())

        st.markdown("### 🧑‍⚕️ Doctor Report")
        st.write(result.doctor_report.summary)

        st.markdown("### 🧑‍🤝‍🧑 Patient Explanation")
        st.write(f"**{result.patient_explanation.headline}**")
        st.write(result.patient_explanation.explanation)
        if result.patient_explanation.medication_table:
            st.markdown("**Medications**")
            st.table(result.patient_explanation.medication_table)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Do:**")
            st.write("\n".join(f"• {x}" for x in result.patient_explanation.do_list))
        with col2:
            st.markdown("**Don't:**")
            st.write("\n".join(f"• {x}" for x in result.patient_explanation.dont_list))
    else:
        st.info("No input processed yet. Enter text, image, or audio from the left panel.")


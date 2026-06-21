import streamlit as st

from utils import *

st.set_page_config(
    page_title="AI Study Buddy",
    page_icon="📚",
    layout="wide"
)

st.title("📚 AI Study Buddy")

st.markdown(
    "Upload lecture notes and chat with them."
)

# ---------------------
# Session State
# ---------------------

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "notes_text" not in st.session_state:
    st.session_state.notes_text = ""

# ---------------------
# Sidebar
# ---------------------

with st.sidebar:

    st.header("Upload Notes")

    pdf_docs = st.file_uploader(
        "Upload PDFs",
        accept_multiple_files=True,
        type="pdf"
    )

    if st.button("Process Notes"):

        if pdf_docs:

            with st.spinner("Reading PDFs..."):

                text = get_pdf_text(pdf_docs)

                chunks = get_chunks(text)

                vector_store = create_vector_store(chunks)

                st.session_state.vector_store = vector_store

                st.session_state.notes_text = text

            st.success("Notes Processed Successfully")

        else:

            st.warning("Upload PDFs first.")

# ---------------------
# Tabs
# ---------------------

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "💬 Chat",
        "📝 Summary",
        "🧠 Flashcards",
        "❓ Quiz"
    ]
)

# =====================
# CHAT
# =====================

with tab1:

    st.subheader("Chat With Notes")

    question = st.text_input(
        "Ask anything from your notes"
    )

    if question:

        if st.session_state.vector_store:

            with st.spinner("Thinking..."):

                answer = ask_question(
                    question,
                    st.session_state.vector_store
                )

                st.write(answer)

        else:

            st.warning(
                "Upload and process notes first."
            )

# =====================
# SUMMARY
# =====================

with tab2:

    st.subheader("Generate Summary")

    if st.button("Create Summary"):

        if st.session_state.notes_text:

            with st.spinner("Generating..."):

                summary = generate_summary(
                    st.session_state.notes_text
                )

                st.markdown(summary)

        else:

            st.warning("Upload notes first.")

# =====================
# FLASHCARDS
# =====================

with tab3:

    st.subheader("Generate Flashcards")

    if st.button("Create Flashcards"):

        if st.session_state.notes_text:

            with st.spinner("Generating..."):

                flashcards = generate_flashcards(
                    st.session_state.notes_text
                )

                st.markdown(flashcards)

        else:

            st.warning("Upload notes first.")

# =====================
# QUIZ
# =====================

with tab4:

    st.subheader("Generate Quiz")

    if st.button("Create Quiz"):

        if st.session_state.notes_text:

            with st.spinner("Generating..."):

                quiz = generate_quiz(
                    st.session_state.notes_text
                )

                st.markdown(quiz)

        else:

            st.warning("Upload notes first.")
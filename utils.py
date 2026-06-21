import os

from dotenv import load_dotenv
load_dotenv()

from pypdf import PdfReader

from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_community.vectorstores import FAISS

from langchain_community.embeddings import HuggingFaceEmbeddings

from langchain_groq import ChatGroq


# -----------------------
# Read PDFs
# -----------------------

def get_pdf_text(pdf_docs):

    text = ""

    for pdf in pdf_docs:

        pdf_reader = PdfReader(pdf)

        for page in pdf_reader.pages:

            page_text = page.extract_text()

            if page_text:
                text += page_text

    return text


# -----------------------
# Split text
# -----------------------

def get_chunks(text):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    return splitter.split_text(text)


# -----------------------
# Embeddings
# -----------------------

def get_embeddings():

    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


# -----------------------
# Create Vector Store
# -----------------------

def create_vector_store(chunks):

    embeddings = get_embeddings()

    vector_store = FAISS.from_texts(
        texts=chunks,
        embedding=embeddings
    )

    return vector_store


# -----------------------
# LLM
# -----------------------

import streamlit as st

def get_llm():
    return ChatGroq(
        groq_api_key=st.secrets["GROQ_API_KEY"],
        model_name="llama-3.3-70b-versatile"
    )

# -----------------------
# Ask Question
# -----------------------

def ask_question(question, vector_store):

    docs = vector_store.similarity_search(
        question,
        k=4
    )

    context = "\n".join(
        [doc.page_content for doc in docs]
    )

    prompt = f"""
    You are an AI Study Assistant.

    Use ONLY the notes provided.

    NOTES:
    {context}

    QUESTION:
    {question}

    Give a detailed answer.
    """

    llm = get_llm()

    response = llm.invoke(prompt)

    return response.content


# -----------------------
# Summary
# -----------------------

def generate_summary(text):

    llm = get_llm()

    prompt = f"""
    Summarize these notes.

    Include:

    1. Main Concepts
    2. Important Definitions
    3. Key Points
    4. Exam Tips

    Notes:
    {text}
    """

    response = llm.invoke(prompt)

    return response.content


# -----------------------
# Flashcards
# -----------------------

def generate_flashcards(text):

    llm = get_llm()

    prompt = f"""
    Create 10 flashcards.

    Format:

    Question:
    Answer:

    Notes:
    {text}
    """

    response = llm.invoke(prompt)

    return response.content


# -----------------------
# Quiz
# -----------------------

def generate_quiz(text):

    llm = get_llm()

    prompt = f"""
    Create 10 MCQs.

    For each MCQ provide:

    Question
    A
    B
    C
    D

    Correct Answer

    Explanation

    Notes:
    {text}
    """

    response = llm.invoke(prompt)

    return response.content

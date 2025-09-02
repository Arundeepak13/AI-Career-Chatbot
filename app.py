# AI Career Assistant Chatbot - Streamlit app
# Attempts to use HuggingFace transformers for response generation.
# If transformers or model download fails, falls back to FAQ-based retrieval using TF-IDF.

import streamlit as st
import time
from typing import Tuple

# Try to import transformers; if not available, we'll use fallback
USE_TRANSFORMERS = True
try:
    from transformers import pipeline, set_seed, Pipeline
except Exception:
    USE_TRANSFORMERS = False

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------
# FAQ fallback dataset (career-focused)
# ---------------------------
FAQ_PAIRS = [
    ("How do I prepare for a Java technical interview?", 
     "Study core Java concepts: OOP, collections, multithreading, JDBC. Practice coding problems on arrays, strings, linked lists, trees. Solve questions on platforms like LeetCode and GeeksforGeeks."),
    ("How should I format my resume for software developer roles?", 
     "Keep it concise (1 page if possible), list technical skills at top, include project bullets showing impact and technologies used, and tailor the resume to each job description."),
    ("What are behavioral interview tips?", 
     "Use the STAR method (Situation, Task, Action, Result), prepare 4-6 stories about teamwork, conflict resolution, leadership, and learning from mistakes."),
    ("How can I improve my chances as a fresher?", 
     "Contribute to open-source, build 2-3 solid projects on GitHub, prepare for core CS fundamentals, and network via LinkedIn and college alumni."),
    ("Which programming languages should I focus on?", 
     "For backend roles focus on Java, Python, or Node.js; for front-end focus on HTML, CSS, JavaScript (React). Learn data structures and algorithms regardless of language."),
    ("What is the best way to practice coding problems?", 
     "Start with easy problems to build confidence, practice regularly, time yourself, read editorial solutions, and learn to write clean, well-documented code."),
    ("How to answer salary expectation questions?", 
     "Research market rates, give a range based on your location and skill level, and emphasize eagerness to learn and grow when you're a fresher."),
    ("How can I prepare for system design as a fresher?", 
     "Focus on basics: REST APIs, databases, caching, load balancing. Study simple designs like URL shortener and design patterns; practice explaining trade-offs."),
    ("How to discuss projects during interviews?", 
     "Briefly explain the problem, your approach, technologies used, your contribution, challenges faced, and measurable results or learnings."),
    ("What should I include in a 'Skills' section?", 
     "List programming languages, frameworks, databases, tools, and relevant soft skills. Be honest and able to discuss the listed items in an interview."),
]

# Pre-compute TF-IDF for FAQ fallback
vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
faq_questions = [q for q, _ in FAQ_PAIRS]
faq_tfidf = vectorizer.fit_transform(faq_questions) if faq_questions else None

# ---------------------------
# Transformer setup function
# ---------------------------
def get_transformer_pipeline():
    if not USE_TRANSFORMERS:
        return None
    try:
        generator = pipeline("text-generation", model="distilgpt2")
        set_seed(42)
        return generator
    except Exception:
        return None

# ---------------------------
# Fallback retrieve-answer using FAQ
# ---------------------------
def faq_answer(user_msg: str, k: int = 1) -> Tuple[str, float]:
    # Fixed: avoid ambiguous truth-value error
    if faq_tfidf is None or faq_tfidf.shape[0] == 0:
        return ("Sorry, I can't find an answer right now.", 0.0)

    query_vec = vectorizer.transform([user_msg])
    sims = cosine_similarity(query_vec, faq_tfidf)[0]
    best_idx = sims.argmax()
    score = float(sims[best_idx])

    if score < 0.1:
        return ("I don't have a specific answer for that — try asking about Java, resumes, interview prep, or projects.", score)

    return (FAQ_PAIRS[best_idx][1], score)

# ---------------------------
# Generate answer (transformer or fallback)
# ---------------------------
def generate_answer(user_msg: str, transformer_pipeline) -> Tuple[str, str]:
    """
    Returns (answer_text, source), where source is 'transformer' or 'faq'
    """
    prompt = user_msg.strip()
    if not prompt:
        return ("Please ask a question about careers, resumes, interviews, or projects.", "faq")

    if transformer_pipeline:
        try:
            out = transformer_pipeline(prompt, max_length=150, num_return_sequences=1)
            text = out[0]['generated_text']
            if text.lower().startswith(prompt.lower()):
                answer = text[len(prompt):].strip()
                if not answer:
                    answer = text
            else:
                answer = text
            if len(answer) > 800:
                answer = answer[:800] + "..."
            return (answer, "transformer")
        except Exception:
            ans, score = faq_answer(prompt)
            return (ans, "faq")
    else:
        ans, score = faq_answer(prompt)
        return (ans, "faq")

# ---------------------------
# Streamlit UI
# ---------------------------
st.set_page_config(page_title="AI Career Assistant", page_icon="💬", layout="wide")
st.title("💬 AI Career Assistant (Chatbot)")
st.write("Ask career, resume, or interview-related questions. The app will use an AI model if available; otherwise it uses an FAQ-based assistant.")

with st.sidebar:
    st.header("About")
    st.write("Career-focused chatbot that helps with resumes, interview prep, job search tips, and project guidance.")
    st.markdown("**Notes:**")
    st.markdown("- The app **prefers** to use a HuggingFace transformer model (downloads on first run).")
    st.markdown("- If the model is unavailable, a fast FAQ-based fallback answers common career questions.")

# Chat history state
if "history" not in st.session_state:
    st.session_state.history = []

# Transformer pipeline state
if "transformer_loaded" not in st.session_state:
    st.session_state.transformer_loaded = False
    st.session_state.transformer_available = False
    st.session_state.transformer = None

if not st.session_state.transformer_loaded:
    with st.spinner("Checking for transformer model availability..."):
        transformer = get_transformer_pipeline()
        if transformer:
            st.session_state.transformer_available = True
            st.session_state.transformer = transformer
        else:
            st.session_state.transformer_available = False
            st.session_state.transformer = None
        st.session_state.transformer_loaded = True

col1, col2 = st.columns([3, 1])

with col1:
    user_input = st.text_input("Type your question here", placeholder="e.g., How do I prepare for a Java interview?")
    if st.button("Send"):
        if user_input.strip():
            answer, source = generate_answer(user_input, st.session_state.transformer)
            st.session_state.history.append((user_input, answer, source))
            time.sleep(0.1)

    st.markdown("### Chat")
    for u, b, src in reversed(st.session_state.history[-10:]):
        st.markdown(f"**You:** {u}")
        if src == "transformer":
            st.markdown(f"**Bot (AI-generated):** {b}")
        else:
            st.markdown(f"**Bot:** {b}")

with col2:
    st.subheader("Tips & Sample Questions")
    st.write("- How do I prepare for a Java technical interview?")
    st.write("- How should I format my resume?")
    st.write("- Suggest projects for my GitHub profile")
    st.write("- How to describe a project in an interview?")

# Footer - model info
st.write("---")
if st.session_state.transformer_available:
    st.success("Transformer model loaded — answers are AI-generated.")
else:
    st.info("Transformer model not available — using FAQ-based assistant (fast & offline).")

st.caption("Built with Streamlit. Transformer-based generation uses a small model (distilgpt2) by default.")

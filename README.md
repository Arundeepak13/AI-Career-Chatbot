# AI Career Assistant Chatbot

A career-focused AI chatbot that helps with resume advice, interview preparation, project suggestions, and job search tips.

## Features
- Ask career-related questions via a chat interface.
- Uses HuggingFace `transformers` (e.g., `distilgpt2`) for AI-generated responses if available.
- Falls back to a fast FAQ-based retrieval system (TF-IDF) when the model or internet is not available.
- Simple Streamlit UI for easy demo and sharing.

## Tech Stack
- Python, Streamlit
- HuggingFace Transformers (optional)
- scikit-learn (for FAQ fallback)
- TF-IDF + cosine similarity for retrieval fallback

## Quick Start

1. Create and activate a virtual environment (recommended)
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate
```

2. Install dependencies
```bash
pip install -r requirements.txt
```

3. Run the app
```bash
streamlit run app.py
```

### Notes
- The first time you run the app with transformers enabled it will download a small model (e.g., `distilgpt2`). This requires an internet connection.
- If you prefer not to download models, the app will automatically use the built-in FAQ fallback which works offline and answers common career questions.
- Keep answers truthful and verify any critical information (e.g., salary numbers) from trusted sources.

## Project Structure
```
AI-Career-Chatbot/
├─ app.py
├─ requirements.txt
├─ README.md
├─ .gitignore
```

## Add to your resume
**AI Career Assistant Chatbot** — Built a career-focused chatbot that provides resume and interview guidance using transformers for text generation; includes an offline FAQ fallback for instant responses. *(Python, Streamlit, HuggingFace, scikit-learn)*

import json
import re
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------- Page Config ----------
st.set_page_config(
    page_title="FAQ Chatbot",
    page_icon="🤖",
    layout="centered"
)

# ---------- Dark Mode Toggle ----------
dark_mode = st.toggle("🌙 Dark Mode")

bg_color = "#0f172a" if dark_mode else "#f8f9fc"
card_color = "#1e293b" if dark_mode else "#ffffff"
text_color = "#e5e7eb" if dark_mode else "#1f2937"
bot_color = "#334155" if dark_mode else "#e5e7eb"
user_color = "#6366f1"

# ---------- Custom CSS ----------
st.markdown(f"""
<style>
body {{
    background-color: {bg_color};
}}

.main {{
    background-color: {bg_color};
}}

.chat-card {{
    background-color: {card_color};
    border-radius: 20px;
    padding: 20px;
    box-shadow: 0 10px 25px rgba(0,0,0,0.1);
}}

.title {{
    text-align: center;
    font-size: 34px;
    font-weight: 700;
    color: {text_color};
}}

.subtitle {{
    text-align: center;
    color: gray;
    margin-bottom: 20px;
}}

.user {{
    background: {user_color};
    color: white;
    padding: 12px 16px;
    border-radius: 18px;
    margin: 10px 0;
    text-align: right;
    max-width: 75%;
    margin-left: auto;
}}

.bot {{
    background: {bot_color};
    color: {text_color};
    padding: 12px 16px;
    border-radius: 18px;
    margin: 10px 0;
    text-align: left;
    max-width: 75%;
    margin-right: auto;
}}

.footer {{
    text-align: center;
    font-size: 12px;
    color: gray;
    margin-top: 15px;
}}
</style>
""", unsafe_allow_html=True)

# ---------- Header ----------
st.markdown("<div class='title'>🤖 FAQ Chatbot</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Smart Assistant for CodeAlpha Internship</div>", unsafe_allow_html=True)

# ---------- Load FAQs ----------
with open("faqs.json", "r") as file:
    faq_data = json.load(file)

questions = list(faq_data.keys())
answers = list(faq_data.values())

# ---------- Text Preprocessing (Stable) ----------
def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text

processed_questions = [preprocess(q) for q in questions]

# ---------- Vectorization ----------
vectorizer = TfidfVectorizer()
question_vectors = vectorizer.fit_transform(processed_questions)

# ---------- Chat History ----------
if "chat" not in st.session_state:
    st.session_state.chat = []

# ---------- Chat Card ----------
st.markdown("<div class='chat-card'>", unsafe_allow_html=True)

user_input = st.text_input("💬 Type your question here")

if st.button("🚀 Send"):
    if user_input.strip():
        user_processed = preprocess(user_input)
        user_vector = vectorizer.transform([user_processed])
        similarity = cosine_similarity(user_vector, question_vectors)
        best_match = similarity.argmax()
        bot_reply = answers[best_match]

        st.session_state.chat.append(("user", user_input))
        st.session_state.chat.append(("bot", bot_reply))

# ---------- Display Chat ----------
for role, msg in st.session_state.chat:
    if role == "user":
        st.markdown(f"<div class='user'>{msg}</div>", unsafe_allow_html=True)
    else:
        st.markdown(f"<div class='bot'>{msg}</div>", unsafe_allow_html=True)

st.markdown("</div>", unsafe_allow_html=True)

# ---------- Footer ----------
st.markdown("<div class='footer'>✨ Developed for CodeAlpha Internship ✨</div>", unsafe_allow_html=True)

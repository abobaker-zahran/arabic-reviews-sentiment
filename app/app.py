import pandas as pd
import streamlit as st
import torch
from transformers import pipeline

MODEL_ID = "abobaker-zahran/arabic-reviews-sentiment-marbert"
EMOJI = {"positive": "😊 إيجابي", "neutral": "😐 محايد", "negative": "😠 سلبي"}
EXAMPLES = {
    "إيجابي": "تطبيق ممتاز والتوصيل سريع جدا",
    "سلبي": "التطبيق بيهنج دايما والخدمة وحشة جدا",
    "محايد": "هل المطعم يوصل لمنطقة المعادي؟",
}

st.set_page_config(page_title="Arabic Reviews Sentiment", page_icon="💬")
st.markdown("<style>textarea{direction:rtl;text-align:right;}</style>", unsafe_allow_html=True)


@st.cache_resource(show_spinner="جاري تحميل الموديل...")
def load_model():
    return pipeline("text-classification", model=MODEL_ID, top_k=None,
                    truncation=True, max_length=64, dtype=torch.bfloat16)


st.title("💬 Arabic Reviews Sentiment")
st.caption("اكتب مراجعة بالعربي، والموديل يقول إيجابي ولا سلبي ولا محايد.")

for col, (name, text) in zip(st.columns(3), EXAMPLES.items()):
    if col.button(f"مثال {name}"):
        st.session_state["text"] = text

text = st.text_area("المراجعة", key="text", height=120)

if st.button("حلّل", type="primary") and text.strip():
    out = load_model()(text)
    if out and isinstance(out[0], list):
        out = out[0]
    scores = {d["label"]: d["score"] for d in out}
    best = max(scores, key=scores.get)
    st.subheader(EMOJI.get(best, best))
    st.caption(f"الثقة: {scores[best]:.0%}")
    st.bar_chart(pd.Series(scores, name="probability"))

with st.expander("عن الموديل"):
    st.markdown(
        f"- موديل [MARBERT]({'https://huggingface.co/' + MODEL_ID}) مضبوط على مراجعات عملاء عربية.\n"
        "- macro-F1 على بيانات الاختبار: **0.663** (مقابل 0.649 للموديل البسيط TF-IDF + LR).\n"
        "- الفئة **المحايدة** هي الأضعف (F1 ≈ 0.26): أغلبها أسئلة وطلبات، وتصنيفها في الداتا مش متسق.\n"
        "- الداتا: Arabic Company Reviews by Fahd Seddik (Kaggle, CC BY-SA 4.0)."
    )
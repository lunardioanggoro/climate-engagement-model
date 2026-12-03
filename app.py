import json
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Unggahan Bertema Iklim", layout="centered")
st.title("Prediksi Sentimen dan Engagement Unggahan Bertema Iklim")
st.warning(
    "Demo akademik. Pada dataset ini model hanya setara tebakan acak "
    "(Tugas A macro F1 ≈ 0,35 vs 0,33; Tugas B ROC-AUC ≈ 0,50). "
    "Hasil tidak boleh dipakai untuk keputusan nyata."
)

@st.cache_resource
def muat(path):
    return joblib.load(path)

opsi = json.load(open("models/opsi.json"))

SENTIMEN = {
    "Logistic Regression + TF-IDF": "models/sentimen_logreg.joblib",
    "Multinomial Naive Bayes + TF-IDF": "models/sentimen_nb.joblib",
}
ENGAGEMENT = {
    "Random Forest": "models/engagement_rf.joblib",
    "Gradient Boosting": "models/engagement_gb.joblib",
}

tab_a, tab_b = st.tabs(["A. Sentimen dari teks", "B. Engagement High/Low"])

with tab_a:
    pilih = st.selectbox("Model", list(SENTIMEN), key="model_a")
    teks = st.text_area("Teks unggahan (bahasa Inggris)", key="teks_a")
    if st.button("Prediksi sentimen") and teks.strip():
        model = muat(SENTIMEN[pilih])
        proba = model.predict_proba([teks])[0]
        hasil = pd.Series(proba, index=model.classes_)
        st.subheader(f"Prediksi: {hasil.idxmax()}")
        st.metric("Confidence", f"{hasil.max():.1%}")
        st.bar_chart(hasil)

with tab_b:
    pilih = st.selectbox("Model", list(ENGAGEMENT), key="model_b")
    platform = st.selectbox("Platform", opsi["platform"])
    topik = st.selectbox("Topik iklim", opsi["climate_topic"])
    lokasi = st.selectbox("Lokasi", opsi["user_location"])
    sentimen = st.selectbox("Sentimen unggahan", opsi["post_sentiment"])
    followers = st.number_input("Jumlah followers", min_value=0, value=5000, step=100)
    bulan = st.slider("Bulan unggah", 1, 12, 6)
    hari = st.selectbox(
        "Hari unggah", [0, 1, 2, 3, 4, 5, 6],
        format_func=lambda i: ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"][i],
    )
    teks_b = st.text_area("Teks unggahan (untuk menghitung panjang)", key="teks_b")

    if st.button("Prediksi engagement"):
        row = pd.DataFrame([{
            "platform": platform, "climate_topic": topik,
            "user_location": lokasi, "post_sentiment": sentimen,
            "user_followers": followers, "bulan_post": bulan,
            "hari_post": hari, "panjang_teks": len(teks_b),
        }])
        model = muat(ENGAGEMENT[pilih])
        proba = model.predict_proba(row)[0]
        hasil = pd.Series(proba, index=["Low", "High"])
        st.subheader(f"Prediksi: {hasil.idxmax()}")
        st.metric("Confidence", f"{hasil.max():.1%}")
        st.bar_chart(hasil)
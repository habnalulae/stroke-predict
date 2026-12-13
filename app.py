# Dashboard Stroke Prediction
# Jalankan: streamlit run app.py

import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, fbeta_score,
    matthews_corrcoef, average_precision_score, roc_auc_score, ConfusionMatrixDisplay
)

st.set_page_config(page_title="Stroke Prediction", page_icon="🌿", layout="wide")


# load data
@st.cache_data
def load_data():
    pred = pd.read_csv("artifacts/prediksi_semua_kombinasi.csv")
    thr = pd.read_csv("artifacts/threshold_semua_kombinasi.csv").set_index("Kombinasi")
    with open("artifacts/meta.json") as f:
        meta = json.load(f)
    return pred, thr, meta


@st.cache_resource
def load_model():
    return joblib.load("artifacts/best_model.joblib")


pred, thr_tuned, meta = load_data()
y_true = pred["y_true"]
semua_kombinasi = [k for k in pred.columns if k != "y_true"]


st.title("🌿 Stroke Prediction")

tab1, tab2 = st.tabs(["Evaluasi Model", "Prediksi Stroke"])


# =====================================================
# TAB 1: EVALUASI MODEL
# =====================================================
with tab1:
    pilihan = st.multiselect(
        "Pilih model + metode resampling",
        semua_kombinasi,
        default=["RF__ClassWeight"],
        format_func=lambda x: x.replace("__", " + ")
    )
    pakai_thr = st.radio("Threshold", ["Default (0,5)", "Tuned"], horizontal=True, key="thr_eval")

    if len(pilihan) == 0:
        st.info("Pilih minimal satu kombinasi.")
    else:
        # hitung metrik tiap kombinasi
        hasil = []
        prediksi = {}

        for kunci in pilihan:
            thr = 0.5 if pakai_thr == "Default (0,5)" else thr_tuned.loc[kunci, "Threshold"]
            prediksi[kunci] = (pred[kunci] >= thr).astype(int)

            hasil.append({
                "Kombinasi": kunci.replace("__", " + "),
                "Threshold": thr,
                "Accuracy": accuracy_score(y_true, prediksi[kunci]),
                "Precision": precision_score(y_true, prediksi[kunci], zero_division=0),
                "Recall": recall_score(y_true, prediksi[kunci]),
                "Specificity": recall_score(y_true, prediksi[kunci], pos_label=0),
                "F1": f1_score(y_true, prediksi[kunci], zero_division=0),
                "F2": fbeta_score(y_true, prediksi[kunci], beta=2),
                "MCC": matthews_corrcoef(y_true, prediksi[kunci]),
                "PR-AUC": average_precision_score(y_true, pred[kunci]),
                "ROC-AUC": roc_auc_score(y_true, pred[kunci])
            })

        hasil = pd.DataFrame(hasil).set_index("Kombinasi")

        st.subheader("Metrik evaluasi")
        st.dataframe(hasil.round(3))

        # kombinasi terbaik (kalau pilih lebih dari satu)
        if len(pilihan) > 1:
            kriteria = st.selectbox("Kombinasi terbaik berdasarkan", ["MCC", "F2", "PR-AUC", "Recall"])
            terbaik = hasil[kriteria].idxmax()
            st.success(f"Kombinasi terbaik: **{terbaik}** ({kriteria} = {hasil[kriteria].max():.3f})")

            fig, ax = plt.subplots(figsize=(7, 0.5 * len(pilihan) + 1.5))
            hasil[kriteria].sort_values().plot(kind="barh", color="#8CC9A1", ax=ax)
            ax.set_xlabel(kriteria)
            ax.set_ylabel("")
            st.pyplot(fig)
            plt.close(fig)

        # confusion matrix
        st.subheader("Confusion matrix")
        kolom = st.columns(3)

        for i, kunci in enumerate(pilihan):
            with kolom[i % 3]:
                fig, ax = plt.subplots(figsize=(3.5, 3))
                ConfusionMatrixDisplay.from_predictions(
                    y_true, prediksi[kunci],
                    display_labels=["Non-stroke", "Stroke"],
                    cmap="Greens", colorbar=False, ax=ax
                )
                ax.set_title(kunci.replace("__", " + "), fontsize=10)
                st.pyplot(fig)
                plt.close(fig)

        st.caption("Evaluasi pada data testing, bersifat eksploratif.")


# =====================================================
# TAB 2: PREDIKSI STROKE
# =====================================================
with tab2:
    st.write(f"Model: **{meta['model_terbaik']} + {meta['strategi']}**")
    pakai_thr2 = st.radio("Threshold", ["Default (0,5)", "Tuned"], horizontal=True, key="thr_pred")

    rentang = meta["rentang_num"]
    pilih_ya_tidak = {0: "Tidak", 1: "Ya"}

    with st.form("form_prediksi"):
        c1, c2 = st.columns(2)

        with c1:
            gender = st.selectbox("Gender", meta["kategori"]["gender"])
            age = st.number_input("Usia (tahun)", min_value=float(rentang["age"][0]),
                                  max_value=float(rentang["age"][1]), value=float(rentang["age"][2]))
            hipertensi = st.selectbox("Hipertensi", [0, 1], format_func=lambda x: pilih_ya_tidak[x])
            jantung = st.selectbox("Penyakit jantung", [0, 1], format_func=lambda x: pilih_ya_tidak[x])
            menikah = st.selectbox("Pernah menikah", meta["kategori"]["ever_married"])

        with c2:
            pekerjaan = st.selectbox("Tipe pekerjaan", meta["kategori"]["work_type"])
            tempat = st.selectbox("Tempat tinggal", meta["kategori"]["Residence_type"])
            glukosa = st.number_input("Rata-rata glukosa (mg/dL)", min_value=float(rentang["avg_glucose_level"][0]),
                                      max_value=float(rentang["avg_glucose_level"][1]),
                                      value=float(rentang["avg_glucose_level"][2]))
            bmi = st.number_input("BMI", min_value=float(rentang["bmi"][0]),
                                  max_value=float(rentang["bmi"][1]), value=float(rentang["bmi"][2]))
            rokok = st.selectbox("Status merokok", meta["kategori"]["smoking_status"])

        tombol = st.form_submit_button("Prediksi")

    if tombol:
        data_input = pd.DataFrame([{
            "gender": gender,
            "age": age,
            "hypertension": hipertensi,
            "heart_disease": jantung,
            "ever_married": menikah,
            "work_type": pekerjaan,
            "Residence_type": tempat,
            "avg_glucose_level": glukosa,
            "bmi": bmi,
            "smoking_status": rokok
        }])

        model = load_model()
        skor = model.predict_proba(data_input)[0, 1]
        thr = 0.5 if pakai_thr2 == "Default (0,5)" else meta["threshold"]

        if skor >= thr:
            st.warning("Hasil prediksi: **Stroke**")
        else:
            st.success("Hasil prediksi: **Non-stroke**")

        st.metric("Skor model", f"{skor * 100:.1f}%")
        st.caption("Bukan alat diagnosis medis. Skor bukan probabilitas risiko sebenarnya.")

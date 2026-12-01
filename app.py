from ast import Not

import streamlit as st
import joblib
import numpy as np
import pandas as pd

# =========================
# JUDUL APLIKASI
# =========================
st.set_page_config(
    page_title="Prediksi Dropout Mahasiswa",
    page_icon="🎓"
)

# =========================
# LOAD MODEL
# =========================
@st.cache_resource
def load_model():
    model_data = joblib.load("model.pkl")

    model = model_data["model"]
    preprocessor = model_data["preprocessor"]
    label_encoder = model_data["label_encoder"]
    feature_columns = model_data["feature_columns"]

    return model, preprocessor, label_encoder, feature_columns


try:
    model, preprocessor, label_encoder, feature_columns = load_model()
except Exception as e:
    st.error(f"Gagal memuat model: {e}")
    st.stop()

# =========================
# INPUT DATA
# =========================
st.title("🎓 Prediksi Dropout Mahasiswa")
st.write(
    "Masukkan data mahasiswa untuk memprediksi "
    "status akademik: Dropout atau Graduate."
)

marital_status = st.number_input(
    "Marital status", 
    min_value=1, 
    max_value=6,
    value=1
)

application_mode = st.number_input(
    "Application mode", 
    min_value=1, 
    max_value=60,
    value=57
)

application_order = st.number_input(
    "Application order", 
    min_value=1, 
    max_value=10,
    value=9
)

course = st.number_input(
    "Course", 
    min_value=1, 
    max_value=10000,
    value=9991
)

daytime_evening = st.number_input(
    "Daytime/evening attendance",
    min_value=0,
    max_value=1,
    value=1
)

previous_qualification = st.number_input(
    "Previous qualification",
    min_value=1,
    value=43
)

previous_qualification_grade = st.number_input(
    "Previous qualification (grade)",
    min_value=0.0,
    max_value=200.0,
    value=200.0
)

nationality = st.number_input(
    "Nationality",
    min_value=1,
    value=109
)

mother_qualification = st.number_input(
    "Mother's qualification",
    min_value=1,
    value=44
)

father_qualification = st.number_input(
    "Father's qualification",
    min_value=1,
    value=44
)

mother_occupation = st.number_input(
    "Mother's occupation",
    min_value=1,
    value=32
)

father_occupation = st.number_input(
    "Father's occupation",
    min_value=1,
    value=46
)

admission_grade = st.number_input(
    "Admission grade",
    min_value=0.0,
    max_value=200.0,
    value=100.0
)

displaced = st.number_input(
    "Displaced",
    min_value=0,
    value=1
)

educational_special_needs = st.number_input(
    "Educational special needs",
    min_value=0,
    value=1
)

debtor = st.number_input(
    "Debtor",
    min_value=0,
    value=1
)

tuition_fees = st.number_input(
    "Tuition fees up to date",
    min_value=0,
    value=1
)

gender = st.number_input(
    "Gender",
    min_value=0,
    value=1
)

scholarship_holder = st.number_input(
    "Scholarship holder",
    min_value=0,
    value=1
)

age = st.number_input(
    "Age at enrollment",
    min_value=18,
    max_value=70,
    value=18
)

international = st.number_input(
    "International",
    min_value=0,
    value=1
)

# Semester 1
curricular_1_credited = st.number_input(
    "Curricular units 1st sem (credited)",
    min_value=0,
    value=1
)

curricular_1_enrolled = st.number_input(
    "Curricular units 1st sem (enrolled)",
    min_value=0,
    value=20
)

curricular_1_evaluations = st.number_input(
    "Curricular units 1st sem (evaluations)",
    min_value=0,
    value=45
)

curricular_1_approved = st.number_input(
    "Curricular units 1st sem (approved)",
    min_value=0,
    value=26
)

curricular_1_grade = st.number_input(
    "Curricular units 1st sem (grade)",
    min_value=0.0,
    max_value=200.0,
    value=100.0
)

curricular_1_without_evaluations = st.number_input(
    "Curricular units 1st sem (without evaluations)",
    min_value=0,
    value=12
)

# Semester 2
curricular_2_credited = st.number_input(
    "Curricular units 2nd sem (credited)",
    min_value=0,
    value=19
)

curricular_2_enrolled = st.number_input(
    "Curricular units 2nd sem (enrolled)",
    min_value=0,
    value=23
)

curricular_2_evaluations = st.number_input(
    "Curricular units 2nd sem (evaluations)",
    min_value=0,
    value=33
)

curricular_2_approved = st.number_input(
    "Curricular units 2nd sem (approved)",
    min_value=0,
    value=23
)

curricular_2_grade = st.number_input(
    "Curricular units 2nd sem (grade)",
    min_value=0.0,
    max_value=200.0,
    value=100.0
)

curricular_2_without_evaluations = st.number_input(
    "Curricular units 2nd sem (without evaluations)",
    min_value=0,
    value=5
)

unemployment_rate = st.number_input(
    "Unemployment rate",
    min_value=0.0,
    max_value=100.0,
    value=20.0
)

inflation_rate = st.number_input(
    "Inflation rate",
    min_value=-10.0,
    max_value=10.0,
    value=10.0
)

gdp = st.number_input(
    "GDP",
    min_value=-5.0,
    max_value=10.0,
    value=5.0
)

# =========================
# PREDIKSI
# =========================
if st.button("🔍 Prediksi", type="primary", use_container_width=True):

    try:
        input_data = pd.DataFrame([{
            "Marital status": marital_status,
            "Application mode": application_mode,
            "Application order": application_order,
            "Course": course,
            "Daytime/evening attendance\t": daytime_evening,
            "Previous qualification": previous_qualification,
            "Previous qualification (grade)": previous_qualification_grade,
            "Nacionality": nationality,
            "Mother's qualification": mother_qualification,
            "Father's qualification": father_qualification,
            "Mother's occupation": mother_occupation,
            "Father's occupation": father_occupation,
            "Admission grade": admission_grade,
            "Displaced": displaced,
            "Educational special needs": educational_special_needs,
            "Debtor": debtor,
            "Tuition fees up to date": tuition_fees,
            "Gender": gender,
            "Scholarship holder": scholarship_holder,
            "Age at enrollment": age,
            "International": international,
            "Curricular units 1st sem (credited)": curricular_1_credited,
            "Curricular units 1st sem (enrolled)": curricular_1_enrolled,
            "Curricular units 1st sem (evaluations)": curricular_1_evaluations,
            "Curricular units 1st sem (approved)": curricular_1_approved,
            "Curricular units 1st sem (grade)": curricular_1_grade,
            "Curricular units 1st sem (without evaluations)": curricular_1_without_evaluations,
            "Curricular units 2nd sem (credited)": curricular_2_credited,
            "Curricular units 2nd sem (enrolled)": curricular_2_enrolled,
            "Curricular units 2nd sem (evaluations)": curricular_2_evaluations,
            "Curricular units 2nd sem (approved)": curricular_2_approved,
            "Curricular units 2nd sem (grade)": curricular_2_grade,
            "Curricular units 2nd sem (without evaluations)": curricular_2_without_evaluations,
            "Unemployment rate": unemployment_rate,
            "Inflation rate": inflation_rate,
            "GDP": gdp
        }])

        # Validasi fitur dan samakan urutannya dengan saat training.
        # input_values sebelumnya tidak pernah didefinisikan; gunakan input_data.
        missing_features = [col for col in feature_columns if col not in input_data.columns]
        if missing_features:
            st.error(
                "Fitur berikut dibutuhkan model tetapi tidak ditemukan pada input: "
                + ", ".join(repr(col) for col in missing_features)
            )
            st.stop()

        input_data = input_data.reindex(columns=feature_columns)

        # Preprocessing
        input_scaled = preprocessor.transform(input_data)

        # Prediction
        prediction = model.predict(input_scaled)

        # Decode hasil prediksi
        result = label_encoder.inverse_transform(
            prediction.astype(int)
        )[0]

        if result == "Dropout":
            st.error(f"📉 Hasil Prediksi: {result}")
        elif result == "Graduate":
            st.success(f"🎓 Hasil Prediksi: {result}")
        else:
            st.info(f"Hasil Prediksi: {result}")

    except Exception as e:
        st.error(f"Terjadi error saat melakukan prediksi: {e}") 

# =========================
# KETERANGAN APLIKASI
# =========================
st.info("Keterangan: Aplikasi ini menggunakan model machine learning untuk memprediksi apakah seorang mahasiswa akan Dropout atau Graduate berdasarkan data yang dimasukkan.")
st.markdown(
    "Marital status: 1=Single, 2=Married, 3=Divorced, 4=Widowed, 5=Separated, 6=Other"
    
    "Application mode: 1=Full-time, 2=Part-time, 3=Distance learning, 4=Other"
    
    "Application order: Urutan aplikasi mahasiswa (1-10)"
    
    "Course: Kode program studi mahasiswa"
    
    "Daytime/evening attendance: 0=Evening, 1=Daytime"
    
    "Previous qualification: Kode kualifikasi sebelumnya"
    
    "Previous qualification (grade): Nilai kualifikasi sebelumnya (0-200)"
    
    "Nationality: Kode kewarganegaraan mahasiswa"
    
    "Mother's qualification: Kode kualifikasi ibu"
    
    "Father's qualification: Kode kualifikasi ayah"
    
    "Mother's occupation: Kode pekerjaan ibu"
    
    "Father's occupation: Kode pekerjaan ayah"
    
    "Admission grade: Nilai penerimaan mahasiswa (0-200)"
    
    "Displaced: 0=No, 1=Yes"
    
    "Educational special needs: 0=No, 1=Yes"
    
    "Debtor: 0=No, 1=Yes"
    
    "Tuition fees up to date: 0=No, 1=Yes"
    
    "Gender: 0=Female, 1=Male"
    
    "Scholarship holder: 0=No, 1=Yes"
    
    "Age at enrollment: Usia mahasiswa saat mendaftar (18-70)"
    
    "International: 0=No, 1=Yes"
    
    "Curricular units 1st sem (credited): Jumlah mata kuliah yang diakui pada semester 1"
    
    "Curricular units 1st sem (enrolled): Jumlah mata kuliah yang diambil pada semester 1"
    
    "Curricular units 1st sem (evaluations): Jumlah mata kuliah yang dievaluasi pada semester 1"
    
    "Curricular units 1st sem (approved): Jumlah mata kuliah yang disetujui pada semester 1"
    
    "Curricular units 1st sem (grade): Nilai rata-rata mata kuliah pada semester 1 (0-200)"
    
    "Curricular units 1st sem (without evaluations): Jumlah mata kuliah tanpa evaluasi pada semester 1"
    
    "Curricular units 2nd sem (credited): Jumlah mata kuliah yang diakui pada semester 2"
    
    "Curricular units 2nd sem (enrolled): Jumlah mata kuliah yang diambil pada semester 2"
    
    "Curricular units 2nd sem (evaluations): Jumlah mata kuliah yang dievaluasi pada semester 2"
    
    "Curricular units 2nd sem (approved): Jumlah mata kuliah yang disetujui pada semester 2"
    
    "Curricular units 2nd sem (grade): Nilai rata-rata mata kuliah pada semester 2 (0-200)"
    
    "Curricular units 2nd sem (without evaluations): Jumlah mata kuliah tanpa evaluasi pada semester 2"
    
    "Unemployment rate: Tingkat pengangguran di negara mahasiswa (%)"
    
    "Inflation rate: Tingkat inflasi di negara mahasiswa (%)"
    
    "GDP: Pertumbuhan Produk Domestik Bruto di negara mahasiswa (%)"
) 

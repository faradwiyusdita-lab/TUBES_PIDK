
import streamlit as st
import pandas as pd
import numpy as np
import statsmodels.api as sm
import folium
import json
import unicodedata
import re

from streamlit_folium import st_folium

st.set_page_config(
    page_title="Peta Produksi Padi Lampung",
    page_icon="🌾",
    layout="wide"
)

st.title("🌾 Peta Produksi Padi Provinsi Lampung")
st.caption("Analisis Regresi Poisson Tahun 2023–2025")

# =====================================
# 1. MEMBACA DATA
# =====================================

@st.cache_data
def baca_data():

    df = pd.read_csv("data_padi.csv", encoding="utf-8-sig")

    data = df.iloc[1:].copy()

    tahun_data = [
        (2023, "Luas Panen Tanaman Padi (ha) (Ha)",
         "Rekap Produksi Padi (ton) (Ton)", "Curah Hujan (mm)"),
        (2024, "Unnamed: 2", "Unnamed: 5", "Unnamed: 8"),
        (2025, "Unnamed: 3", "Unnamed: 6", "Unnamed: 9")
    ]

    hasil = []

    for _, baris in data.iterrows():

        kabupaten = baris["Kabupaten/Kota"]

        if pd.isna(kabupaten):
            continue

        for tahun, luas, produksi, hujan in tahun_data:

            hasil.append({
                "kabupaten": kabupaten,
                "tahun": tahun,
                "luas_panen": baris[luas],
                "produksi": baris[produksi],
                "curah_hujan": baris[hujan]
            })

    hasil = pd.DataFrame(hasil)

    for kolom in ["luas_panen", "produksi", "curah_hujan"]:
        hasil[kolom] = pd.to_numeric(
            hasil[kolom].astype(str).str.replace(",", ".", regex=False),
            errors="coerce"
        )

    return hasil.dropna()


data = baca_data()

# =====================================
# 2. REGRESI POISSON
# =====================================

X = data[["luas_panen", "curah_hujan"]]
X = sm.add_constant(X)
Y = data["produksi"]

model = sm.GLM(
    Y,
    X,
    family=sm.families.Poisson()
)

hasil_model = model.fit()

data["prediksi"] = hasil_model.predict(X)

dispersi = (
    hasil_model.pearson_chi2 /
    hasil_model.df_resid
)

# =====================================
# 3. NORMALISASI NAMA WILAYAH
# =====================================

def normalisasi_nama(nama):

    nama = str(nama).lower().strip()

    nama = unicodedata.normalize(
        "NFKD", nama
    ).encode("ascii", "ignore").decode()

    nama = re.sub(
        r"^(kabupaten|kab\.|kota)\s+",
        "",
        nama
    )

    return re.sub(r"[^a-z0-9]", "", nama)


data["kode_nama"] = data["kabupaten"].apply(normalisasi_nama)

# =====================================
# 4. MEMBACA PETA GEOJSON
# =====================================

with open("lampung_kabkota.geojson", encoding="utf-8") as f:
    geojson = json.load(f)


def nama_geojson(properties):

    for kolom in [
        "name", "NAMOBJ", "WADMKK", "nama", "kabupaten"
    ]:
        if kolom in properties:
            return properties[kolom]

    return None


for fitur in geojson["features"]:

    nama = nama_geojson(fitur["properties"])

    fitur["properties"]["kode_nama"] = (
        normalisasi_nama(nama) if nama else ""
    )

# =====================================
# 5. PILIHAN TAHUN DAN DATA
# =====================================

col1, col2 = st.columns(2)

with col1:
    tahun = st.selectbox(
        "Pilih Tahun",
        [2023, 2024, 2025]
    )

with col2:
    pilihan = st.selectbox(
        "Pilih Variabel Peta",
        [
            "Produksi Aktual",
            "Produksi Prediksi",
            "Luas Panen",
            "Curah Hujan"
        ]
    )

kolom_peta = {
    "Produksi Aktual": "produksi",
    "Produksi Prediksi": "prediksi",
    "Luas Panen": "luas_panen",
    "Curah Hujan": "curah_hujan"
}

kolom = kolom_peta[pilihan]

data_peta = data[data["tahun"] == tahun].copy()

# =====================================
# 6. MEMASUKKAN DATA KE PETA
# =====================================

nilai_wilayah = {}

for _, baris in data_peta.iterrows():

    nilai_wilayah[baris["kode_nama"]] = {
        "kabupaten": baris["kabupaten"],
        "produksi": baris["produksi"],
        "prediksi": baris["prediksi"],
        "luas_panen": baris["luas_panen"],
        "curah_hujan": baris["curah_hujan"],
        "nilai": baris[kolom]
    }

for fitur in geojson["features"]:

    kode = fitur["properties"]["kode_nama"]

    fitur["properties"].update(
        nilai_wilayah.get(kode, {})
    )

# =====================================
# 7. MEMBUAT PETA
# =====================================

peta = folium.Map(
    location=[-5.0, 105.0],
    zoom_start=8,
    tiles="CartoDB positron"
)

folium.Choropleth(
    geo_data=geojson,
    data=data_peta,
    columns=["kode_nama", kolom],
    key_on="feature.properties.kode_nama",
    fill_color="YlGn",
    fill_opacity=0.8,
    line_opacity=0.7,
    legend_name=pilihan
).add_to(peta)

folium.GeoJson(
    geojson,
    tooltip=folium.GeoJsonTooltip(
        fields=[
            "kabupaten",
            "nilai",
            "produksi",
            "prediksi",
            "luas_panen",
            "curah_hujan"
        ],
        aliases=[
            "Kabupaten/Kota:",
            "Nilai peta:",
            "Produksi aktual:",
            "Produksi prediksi:",
            "Luas panen:",
            "Curah hujan:"
        ],
        localize=True
    ),
    style_function=lambda feature: {
        "fillOpacity": 0,
        "color": "black",
        "weight": 1
    }
).add_to(peta)

# =====================================
# 8. MENAMPILKAN PETA
# =====================================

st.subheader(f"{pilihan} Kabupaten/Kota Tahun {tahun}")

st_folium(
    peta,
    height=600,
    use_container_width=True
)

# =====================================
# 9. RINGKASAN DATA
# =====================================

st.subheader("Ringkasan Data")

c1, c2, c3 = st.columns(3)

c1.metric(
    "Produksi Aktual",
    f"{data_peta['produksi'].sum():,.2f} ton"
)

c2.metric(
    "Produksi Prediksi",
    f"{data_peta['prediksi'].sum():,.2f} ton"
)

c3.metric(
    "Rata-rata Curah Hujan",
    f"{data_peta['curah_hujan'].mean():,.2f} mm"
)

st.subheader("Tabel Data dan Prediksi")

st.dataframe(
    data_peta[
        [
            "kabupaten",
            "tahun",
            "luas_panen",
            "curah_hujan",
            "produksi",
            "prediksi"
        ]
    ],
    use_container_width=True
)

st.subheader("Hasil Regresi Poisson")

st.write("Nilai Overdispersion:", round(dispersi, 4))

if dispersi > 1:
    st.warning("Terdapat indikasi overdispersion.")

with st.expander("Lihat hasil estimasi model"):
    st.text(hasil_model.summary())

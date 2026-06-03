import streamlit as st
import pandas as pd
import numpy as np

from sklearn.cluster import KMeans
from streamlit_folium import st_folium
import folium

# -------------------
# 페이지 설정
# -------------------
st.set_page_config(
    page_title="세계 지진 위험도 분석 시스템",
    layout="wide"
)

st.title("세계 지진 위험도 분석 시스템")

st.write(
    "위도와 경도를 입력하면 주변 지진 데이터를 기반으로 위험도를 분석합니다."
)

# -------------------
# 데이터 불러오기
# -------------------
@st.cache_data
def load_data():

    df = pd.read_csv("Eartquakes-1990-2023.csv")

    # 컬럼명 확인 후 수정
    df.columns = [c.strip() for c in df.columns]

    return df

df = load_data()

# -------------------
# 컬럼 자동 탐색
# -------------------
lat_col = None
lon_col = None
mag_col = None

for col in df.columns:

    low = col.lower()

    if "lat" in low:
        lat_col = col

    if "lon" in low or "lng" in low:
        lon_col = col

    if "mag" in low:
        mag_col = col

# -------------------
# 입력창
# -------------------
lat_input = st.number_input(
    "위도 입력",
    value=37.5,
    step=0.1
)

lon_input = st.number_input(
    "경도 입력",
    value=127.0,
    step=0.1
)

# -------------------
# 분석 버튼
# -------------------
if st.button("위험도 분석"):

    # 결측 제거
    data = df[[lat_col, lon_col, mag_col]].dropna()

    # -------------------
    # 사용자 위치 주변 지진 추출
    # -------------------
    radius = 10

    nearby = data[
        (abs(data[lat_col] - lat_input) < radius)
        &
        (abs(data[lon_col] - lon_input) < radius)
    ]

    if len(nearby) < 10:
        nearby = data.sample(
            min(1000, len(data)),
            random_state=42
        )

    # -------------------
    # KMeans
    # -------------------
    X = nearby[[mag_col]]

    kmeans = KMeans(
        n_clusters=3,
        random_state=42,
        n_init=10
    )

    nearby["cluster"] = kmeans.fit_predict(X)

    centers = kmeans.cluster_centers_.flatten()

    risk_cluster = np.argmax(centers)

    # -------------------
    # 위험도 판단
    # -------------------
    user_near = nearby[
        (abs(nearby[lat_col] - lat_input) < 3)
        &
        (abs(nearby[lon_col] - lon_input) < 3)
    ]

    if len(user_near) == 0:

        risk_text = "낮음"

    else:

        high_count = len(
            user_near[
                user_near["cluster"] == risk_cluster
            ]
        )

        if high_count >= 10:
            risk_text = "높음"

        elif high_count >= 3:
            risk_text = "보통"

        else:
            risk_text = "낮음"

    st.subheader(f"예상 위험도: {risk_text}")

    # -------------------
    # 지도 생성
    # -------------------
    m = folium.Map(
        location=[lat_input, lon_input],
        zoom_start=4
    )

    # 사용자 위치
    folium.Marker(
        [lat_input, lon_input],
        tooltip="입력 위치",
        icon=folium.Icon(color="black")
    ).add_to(m)

    colors = {
        0: "green",
        1: "blue",
        2: "red"
    }

    for _, row in nearby.iterrows():

        folium.CircleMarker(
            location=[
                row[lat_col],
                row[lon_col]
            ],
            radius=4,
            color=colors[row["cluster"]],
            fill=True
        ).add_to(m)

    st_folium(
        m,
        width=900,
        height=600
    )
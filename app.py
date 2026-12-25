import json
import pickle
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from sklearn.neighbors import NearestNeighbors

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "data" / "kmeans.pkl"
INDEX_PATH = BASE_DIR / "data" / "index.csv"


@st.cache_resource
def load_state():
    with open(MODEL_PATH, "rb") as file:
        artifact = pickle.load(file)
    frame = pd.read_csv(INDEX_PATH)
    vectors = np.vstack(
        [
            np.asarray(json.loads(value), dtype=np.float32)
            for value in frame["vector"]
        ]
    )
    index = NearestNeighbors(n_neighbors=10, metric="cosine", algorithm="brute")
    index.fit(vectors)
    sift = cv2.SIFT_create(nfeatures=artifact["sift_nfeatures"])
    return artifact, frame, index, sift


def encode(image, artifact, sift):
    rgb = ImageOps.exif_transpose(image.convert("RGB"))
    gray = np.array(rgb.convert("L"))
    _, descriptors = sift.detectAndCompute(gray, None)
    n_clusters = artifact["n_clusters"]
    if descriptors is None or len(descriptors) == 0:
        return np.zeros(n_clusters, dtype=np.float32)
    labels = artifact["model"].predict(descriptors.astype(np.float32))
    histogram = np.bincount(labels, minlength=n_clusters).astype(np.float32)
    norm = np.linalg.norm(histogram)
    if norm > 0:
        histogram /= norm
    return histogram


st.set_page_config(page_title="Поиск похожих изображений", layout="wide")
st.title("Поиск похожих изображений")

artifact, frame, index, sift = load_state()

uploaded_file = st.file_uploader(
    "Выберите изображение",
    type=["png", "jpg", "jpeg", "webp", "tiff"],
)
k = st.slider("Количество похожих изображений", min_value=1, max_value=10, value=5)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    image = ImageOps.exif_transpose(image)
    vector = encode(image, artifact, sift)
    st.subheader("Загруженное изображение")
    st.image(image, width=320)
    if np.linalg.norm(vector) == 0:
        st.warning("На изображении не найдено ключевых точек.")
    else:
        distances, indices = index.kneighbors(vector.reshape(1, -1), n_neighbors=k)
        result = frame.iloc[indices[0]][["id", "path"]].copy()
        result["distance"] = distances[0]
        result.insert(0, "rank", range(1, k + 1))
        st.subheader("Похожие изображения")
        columns = st.columns(k)
        for column, (_, row) in zip(columns, result.iterrows()):
            path = BASE_DIR / row["path"]
            with column:
                st.image(str(path), caption=f"{int(row['rank'])}. {path.name}", width=220)
                st.caption(f"Косинусное расстояние: {row['distance']:.4f}")
        st.dataframe(result, width="stretch")

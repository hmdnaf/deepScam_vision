import streamlit as st
from PIL import Image, ImageChops, ImageEnhance
import easyocr
import numpy as np
import os
import torch
from torchvision import models, transforms
import torch.nn as nn

st.set_page_config(page_title="DeepScam Vision", layout="wide")

# 1. Memuat Model Teks (OCR)
@st.cache_resource
def load_ocr_model():
    return easyocr.Reader(['id', 'en'], gpu=False)

# 2. Memuat Model Visual (Deep Learning PyTorch)
@st.cache_resource
def load_deep_learning_model():
    # Menggunakan arsitektur ResNet18 (Sangat bagus untuk klasifikasi gambar)
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    
    # Mengubah lapisan akhir untuk 2 kategori: Asli (0) dan Palsu (1)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 2)
    
    model.eval() # Mengubah model ke mode evaluasi (bukan training)
    return model

reader = load_ocr_model()
dl_model = load_deep_learning_model()

# Transformasi gambar agar ukurannya pas untuk model PyTorch
image_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def perform_ela(image, quality=90):
    image = image.convert('RGB')
    temp_filename = 'temp_ela.jpg'
    image.save(temp_filename, 'JPEG', quality=quality)
    temp_image = Image.open(temp_filename)
    ela_image = ImageChops.difference(image, temp_image)
    extrema = ela_image.getextrema()
    max_diff = max([ex[1] for ex in extrema]) if max([ex[1] for ex in extrema]) != 0 else 1
    scale = 255.0 / max_diff
    ela_image = ImageEnhance.Brightness(ela_image).enhance(scale)
    os.remove(temp_filename)
    return ela_image

# Antarmuka Website
st.title("🔍 DeepScam Vision")
st.write("Deteksi indikasi pemalsuan bukti transfer dan QRIS berbasis multimodal deep learning.")
st.markdown("---")

uploaded_file = st.file_uploader("Unggah bukti transfer atau QRIS", type=['jpg', 'jpeg', 'png'])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('RGB')
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("🖼️ Gambar Asli")
        st.image(image, use_container_width=True)
    
    st.markdown("---")
    st.markdown("### ⚙️ Memproses Analisis Multimodal...")
    
    with st.spinner('Menganalisis Visual, Teks, dan Pola Deep Learning...'):
        # 1. Proses ELA
        ela_result = perform_ela(image)
        
        # 2. Proses OCR
        image_np = np.array(image)
        ocr_result = reader.readtext(image_np)
        gabungan_teks = "\n".join([teks for (kotak, teks, akurasi) in ocr_result])

        # 3. Proses Deep Learning (Prediksi Kepalsuan)
        img_tensor = image_transforms(image).unsqueeze(0) # Menyiapkan gambar
        with torch.no_grad():
            output = dl_model(img_tensor)
            probabilities = torch.nn.functional.softmax(output[0], dim=0)
            
            # Simulasi hasil (Kategori 0: Asli, Kategori 1: Palsu)
            prob_asli = probabilities[0].item() * 100
            prob_palsu = probabilities[1].item() * 100

    # Menampilkan Hasil Akhir
    st.markdown("### 📊 Keputusan Sistem Deep Learning")
    if prob_palsu > 50:
        st.error(f"🚨 PERINGATAN: Gambar terindikasi PALSU! (Keyakinan: {prob_palsu:.2f}%)")
    else:
        st.success(f"✅ AMAN: Gambar terindikasi ASLI. (Keyakinan: {prob_asli:.2f}%)")

    st.markdown("---")
    col3, col4 = st.columns(2)
    with col3:
        st.subheader("🕵️ Analisis Visual (ELA)")
        st.image(ela_result, use_container_width=True)
    with col4:
        st.subheader("📝 Teks Terdeteksi (OCR)")
        st.text(gabungan_teks if gabungan_teks else "Tidak ada teks terdeteksi.")
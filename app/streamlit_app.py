# FILE: app/streamlit_app.py
import streamlit as st
import numpy as np
import cv2
import joblib
import importlib.util
import matplotlib.pyplot as plt
from PIL import Image
import os

# ==========================================
# IMPORT CÁC HÀM TRÍCH XUẤT TỪ SRC/
# ==========================================
# Dùng importlib để tránh lỗi tên file bắt đầu bằng số
spec_feat = importlib.util.spec_from_file_location("feat_ext", "src/05_feature_extraction.py")
feat_module = importlib.util.module_from_spec(spec_feat)
spec_feat.loader.exec_module(feat_module)

extract_lbp = feat_module.extract_lbp
extract_glcm = feat_module.extract_glcm
extract_hog = feat_module.extract_hog

def extract_features_from_array(img_array):
    """Trích xuất LBP, GLCM, HOG trực tiếp từ mảng numpy ảnh."""
    img_resized = cv2.resize(img_array, (224, 224))
    img_float = img_resized.astype(np.float32) / 255.0

    lbp_feat  = extract_lbp(img_float)   
    glcm_feat = extract_glcm(img_float)  
    hog_feat  = extract_hog(img_float)   

    return np.concatenate([lbp_feat, glcm_feat, hog_feat])

# ==========================================
# LOAD MODELS (CACHE ĐỂ TỐI ƯU TỐC ĐỘ)
# ==========================================
@st.cache_resource
def load_models():
    # Tải các mô hình từ thư mục models/
    svm = joblib.load('models/svm_model.pkl')
    rf = joblib.load('models/rf_model.pkl')
    scaler = joblib.load('models/scaler.pkl')
    pca = joblib.load('models/pca.pkl') 
    return svm, rf, scaler, pca

# ==========================================
# GIAO DIỆN CHÍNH
# ==========================================
# Cấu hình trang
st.set_page_config(page_title='Phân Loại Khối U Vú', page_icon='🔬', layout='wide')

st.title('🔬 Hệ Thống Phân Loại Khối U Vú Từ Ảnh Mô Bệnh Học')
st.markdown('**Dự đoán Lành tính (Benign) / Ác tính (Malignant)** sử dụng SVM & Random Forest')
st.divider()

# Chia bố cục màn hình làm 2 cột
col1, col2 = st.columns([1, 1.2])

with col1:
    st.subheader('📤 Tải Lên Ảnh Mô Bệnh Học')
    # Cho phép người dùng upload ảnh
    uploaded_file = st.file_uploader('Chọn ảnh H&E (.png, .jpg, .tif)', type=['png','jpg','jpeg','tif'])
    
    model_choice = st.radio('Chọn Mô hình Dự đoán:', ['Random Forest', 'SVM', 'Kết hợp (Ensemble)'])

if uploaded_file is not None:
    # Đọc và hiển thị ảnh
    img = Image.open(uploaded_file).convert('RGB')
    img_array = np.array(img)

    with col1:
        st.image(img, caption='Ảnh đầu vào', use_container_width=True)

    with col2:
        st.subheader('🔍 Kết Quả Phân Tích')
        with st.spinner('Máy đang trích xuất đặc trưng và chẩn đoán...'):
            svm, rf, scaler, pca = load_models()

            # Trích xuất và chuẩn hóa đặc trưng
            features = extract_features_from_array(img_array)
            features_scaled = scaler.transform([features])

            # Dự đoán dựa trên mô hình đã chọn
            if model_choice == 'Random Forest':
                prob = rf.predict_proba(features_scaled)[0]
            
            elif model_choice == 'SVM':
                # SVM cần qua màng lọc nén PCA trước
                features_pca = pca.transform(features_scaled)
                prob = svm.predict_proba(features_pca)[0]
            
            else: 
                # Ensemble (Lấy trung bình của cả 2)
                p_rf = rf.predict_proba(features_scaled)[0]
                features_pca = pca.transform(features_scaled)
                p_svm = svm.predict_proba(features_pca)[0]
                prob = (p_svm + p_rf) / 2

            # Hiển thị kết quả
            pred_class = 'Malignant (Ác tính - Ung Thư)' if prob[1] > 0.5 else 'Benign (Lành tính)'
            confidence = max(prob) * 100

            if prob[1] > 0.5:
                st.error(f'⚠️ KẾT LUẬN: {pred_class}')
            else:
                st.success(f'✅ KẾT LUẬN: {pred_class}')

            # Các cột thông số phụ
            m1, m2, m3 = st.columns(3)
            m1.metric('Độ tin cậy', f'{confidence:.1f}%')
            m2.metric('Xác suất Ác tính', f'{prob[1]*100:.1f}%')
            m3.metric('Xác suất Lành tính', f'{prob[0]*100:.1f}%')

            # Vẽ biểu đồ phân phối xác suất
            fig, ax = plt.subplots(figsize=(6, 2.5))
            ax.barh(['Lành tính (Benign)', 'Ác tính (Malignant)'], [prob[0], prob[1]], color=['#2ecc71','#e74c3c'])
            ax.set_xlim(0, 1)
            ax.axvline(0.5, color='black', linestyle='--', alpha=0.5)
            ax.set_title('Phân phối xác suất dự đoán')
            st.pyplot(fig)

        st.warning('⚠️ Hệ thống này chỉ mang tính chất hỗ trợ đồ án học thuật. Kết luận cuối cùng phải dựa trên đánh giá của bác sĩ chuyên khoa!')
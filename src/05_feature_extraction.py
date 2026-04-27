# FILE: src/05_feature_extraction.py
import cv2
import numpy as np
import pandas as pd
import os
import joblib
import sys
import importlib.util
from pathlib import Path
from skimage.feature import local_binary_pattern, graycomatrix, graycoprops, hog

# ==========================================
# IMPORT MACENKO NORMALIZER (Fix lỗi tên file có số)
# ==========================================
try:
    spec = importlib.util.spec_from_file_location("stain_norm", "src/03_stain_normalization.py")
    stain_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stain_module)
    MacenkoNormalizer = stain_module.MacenkoNormalizer
except Exception as e:
    print(f"⚠️ Không thể load MacenkoNormalizer (sẽ trích xuất trên ảnh gốc): {e}")
    MacenkoNormalizer = None

# ==========================================
# CÁC HÀM TRÍCH XUẤT ĐẶC TRƯNG
# ==========================================
def extract_lbp(img, radius=1, n_points=8):
    """Trích xuất đặc trưng LBP (Local Binary Pattern) - ~58 bins [cite: 250-252, 256-261]."""
    if len(img.shape) == 3:
        gray = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    else:
        gray = img

    lbp = local_binary_pattern(gray, n_points, radius, method='uniform')
    n_bins = n_points * (n_points - 1) + 3
    hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins), density=True)
    return hist

def extract_glcm(img, distances=[1, 2], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4]):
    """Trích xuất đặc trưng GLCM (Gray Level Co-occurrence Matrix) [cite: 274-275, 277-283]."""
    if len(img.shape) == 3:
        gray = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    else:
        gray = img

    # Giảm mức xám xuống 64 mức để tăng tốc
    gray = (gray // 4).astype(np.uint8)

    glcm = graycomatrix(gray, distances=distances, angles=angles, levels=64, symmetric=True, normed=True)

    features = []
    props = ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation']
    for prop in props:
        values = graycoprops(glcm, prop)
        features.append(values.mean())   
        features.append(values.std())    
    return np.array(features)

def extract_hog(img, pixels_per_cell=(16, 16), cells_per_block=(2, 2)):
    """Trích xuất đặc trưng HOG (Histogram of Oriented Gradients) [cite: 299-301, 303-308]."""
    if len(img.shape) == 3:
        gray = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    else:
        gray = img

    features = hog(
        gray,
        orientations=9,
        pixels_per_cell=pixels_per_cell,
        cells_per_block=cells_per_block,
        block_norm='L2-Hys',
        transform_sqrt=True,
        feature_vector=True
    )
    return features

# ==========================================
# PIPELINE TỔNG HỢP
# ==========================================
def extract_all_features(img_path, normalizer=None):
    """Đọc ảnh -> Chuẩn hóa màu -> LBP + GLCM + HOG [cite: 324-328]."""
    img = cv2.imread(str(img_path))
    if img is None:
        raise ValueError(f"Không thể đọc ảnh: {img_path}")
        
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224, 224))

    # Chuẩn hóa màu sắc Macenko (nếu có)
    if normalizer is not None:
        img = normalizer.transform(img)

    # Normalize về [0,1]
    img_float = img.astype(np.float32) / 255.0

    # Trích xuất từng loại đặc trưng
    lbp_feat  = extract_lbp(img_float)   
    glcm_feat = extract_glcm(img_float)  
    hog_feat  = extract_hog(img_float)   

    # Nối tất cả thành một vector
    combined = np.concatenate([lbp_feat, glcm_feat, hog_feat])
    return combined

def build_feature_matrix(metadata_df, normalizer=None, save_path=None):
    """Xây dựng ma trận đặc trưng X và vector nhãn y cho toàn dataset [cite: 345-347]."""
    X, y = [], []
    total_imgs = len(metadata_df)
    print(f'Đang trích xuất đặc trưng từ {total_imgs} ảnh...')
    
    for i, row in metadata_df.iterrows():
        # In tiến độ mỗi 200 ảnh
        if i % 200 == 0 and i > 0:
            print(f'Tiến độ: {i}/{total_imgs}')
            
        try:
            # Ưu tiên lấy ảnh từ quá trình augment (nếu có)
            img_path = row['aug_path'] if 'aug_path' in row else row['path']
            
            feat = extract_all_features(img_path, normalizer)
            X.append(feat)
            
            # Gán nhãn: 0 cho benign (Lành tính), 1 cho malignant (Ác tính)
            y.append(0 if row['label'] == 'benign' else 1)
            
        except Exception as e:
            print(f'⚠️ Lỗi tại {img_path}: {e}')
            
    X, y = np.array(X), np.array(y)
    
    if save_path:
        os.makedirs(Path(save_path).parent, exist_ok=True)
        np.save(save_path + '_X.npy', X)
        np.save(save_path + '_y.npy', y)
        print(f'✅ Đã lưu features vào: {save_path}_X.npy và {save_path}_y.npy')
        
    return X, y

# ==========================================
# THỰC THI (MAIN)
# ==========================================
if __name__ == '__main__':
    print("Bắt đầu quy trình trích xuất đặc trưng (Feature Extraction)...")
    
    metadata_path = 'data/metadata_augmented.csv'
    if not os.path.exists(metadata_path):
        print(f"❌ Lỗi: Không tìm thấy {metadata_path}. Hãy chạy 04_augmentation.py trước.")
        exit()
        
    df = pd.read_csv(metadata_path)
    
    # Load model Macenko để chuẩn hóa màu (nếu có)
    normalizer = None
    normalizer_path = 'models/macenko_normalizer.pkl'
    if os.path.exists(normalizer_path) and MacenkoNormalizer is not None:
        print("Đã tìm thấy Macenko Normalizer, sẽ áp dụng chuẩn hóa màu trước khi trích xuất.")
        normalizer = joblib.load(normalizer_path)
    else:
        print("Không tìm thấy Macenko Normalizer. Trích xuất trực tiếp trên ảnh.")
    
    # Xây dựng ma trận đặc trưng
    save_prefix = 'data/features/breakhis'
    X, y = build_feature_matrix(df, normalizer=normalizer, save_path=save_prefix)
    
    print("-" * 50)
    print(f"✅ Hoàn tất! Kích thước ma trận X (dữ liệu): {X.shape}")
    print(f"✅ Kích thước vector y (nhãn): {y.shape}")
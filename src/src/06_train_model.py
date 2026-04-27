# FILE: src/06_train_model.py
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

# ==========================================
# 1. CHIA TẬP DỮ LIỆU THEO BỆNH NHÂN
# ==========================================
def split_by_patient(metadata_df, X, y, test_size=0.15, val_size=0.15, random_state=42):
    """Chia dữ liệu theo patient ID để tránh rò rỉ dữ liệu [cite: 366-369]."""
    def get_patient_id(path):
        name = Path(path).stem
        if 'SOB' in name:
            name = name[name.find('SOB'):]
        parts = name.split('-')
        return f'{parts[1]}-{parts[2]}' if len(parts) >= 3 else name

    path_col = 'aug_path' if 'aug_path' in metadata_df.columns else 'path'
    metadata_df['patient_id'] = metadata_df[path_col].apply(get_patient_id)
    patients = metadata_df['patient_id'].unique().tolist()

    train_val_p, test_p = train_test_split(patients, test_size=test_size, random_state=random_state)
    train_p, val_p = train_test_split(train_val_p, test_size=val_size/(1-test_size), random_state=random_state)

    train_idx = np.where(metadata_df['patient_id'].isin(train_p))[0].tolist()
    val_idx   = np.where(metadata_df['patient_id'].isin(val_p))[0].tolist()
    test_idx  = np.where(metadata_df['patient_id'].isin(test_p))[0].tolist()
    
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val     = X[val_idx], y[val_idx]
    X_test, y_test   = X[test_idx], y[test_idx]
    
    return X_train, X_val, X_test, y_train, y_val, y_test

# ==========================================
# 2. CHUẨN HÓA ĐẶC TRƯNG & ÁP DỤNG PCA
# ==========================================
def scale_features(X_train, X_val, X_test):
    """Chuẩn hóa StandardScaler [cite: 394-395]."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)   
    X_val_scaled   = scaler.transform(X_val)         
    X_test_scaled  = scaler.transform(X_test)        
    return X_train_scaled, X_val_scaled, X_test_scaled, scaler

def apply_pca(X_train, X_val, X_test, variance=0.95):
    """
    Ép dữ liệu bằng PCA để giảm chiều đặc trưng cho SVM .
    Giữ lại 95% lượng thông tin quan trọng nhất.
    """
    pca = PCA(n_components=variance, random_state=42)
    X_train_pca = pca.fit_transform(X_train)
    X_val_pca = pca.transform(X_val)
    X_test_pca = pca.transform(X_test)
    return X_train_pca, X_val_pca, X_test_pca, pca

# ==========================================
# 3. HUẤN LUYỆN MÔ HÌNH
# ==========================================
def train_svm(X_train, y_train):
    """Huấn luyện mô hình SVM [cite: 402-404]."""
    svm = SVC(C=10, kernel='rbf', gamma='scale', probability=True, random_state=42)
    svm.fit(X_train, y_train)
    return svm

def train_random_forest(X_train, y_train):
    """Huấn luyện mô hình Random Forest [cite: 436-438]."""
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    return rf

def plot_feature_importance(rf_model, top_n=20):
    importances = rf_model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]
    
    plt.figure(figsize=(10, 6))
    plt.title('Top 20 Đặc trưng quan trọng (Random Forest)')
    plt.bar(range(top_n), importances[indices])
    plt.xticks(range(top_n), indices, rotation=45)
    plt.tight_layout()
    os.makedirs('outputs', exist_ok=True)
    plt.savefig('outputs/feature_importance.png')
    plt.close()

# ==========================================
# THỰC THI CHÍNH
# ==========================================
if __name__ == '__main__':
    print("▶️ BẮT ĐẦU CHẠY CHƯƠNG TRÌNH HUẤN LUYỆN...")
    
    metadata_path = 'data/metadata_augmented.csv'
    X_path = 'data/features/breakhis_X.npy'
    y_path = 'data/features/breakhis_y.npy'
    
    df = pd.read_csv(metadata_path)
    X = np.load(X_path)
    y = np.load(y_path)
    
    print(f"✅ Đã tải xong {len(X)} bức ảnh. Bắt đầu chia tập dữ liệu...")
    X_train, X_val, X_test, y_train, y_val, y_test = split_by_patient(df, X, y)
    
    print("⏳ Đang chuẩn hóa (Scale) dữ liệu...")
    X_train_s, X_val_s, X_test_s, scaler = scale_features(X_train, X_val, X_test)
    
    # Ép dữ liệu (Chỉ dành riêng cho SVM vì RF tự xử lý được dữ liệu lớn) [cite: 438, 683]
    print(f"⏳ Đang ép dữ liệu bằng PCA (từ {X_train_s.shape[1]} chiều)...")
    X_train_pca, X_val_pca, X_test_pca, pca_model = apply_pca(X_train_s, X_val_s, X_test_s)
    print(f"✅ Ép thành công! Kích thước dữ liệu cho SVM giảm xuống chỉ còn: {X_train_pca.shape[1]} chiều!")
    
    # Lưu tập test (Lưu cả bản gốc cho RF và bản nén PCA cho SVM)
    np.save('data/features/test_X_scaled.npy', X_test_s)
    np.save('data/features/test_X_pca.npy', X_test_pca)
    np.save('data/features/test_y.npy', y_test)
    
    print("⏳ Đang huấn luyện Random Forest (trên dữ liệu nguyên bản)...")
    rf_model = train_random_forest(X_train_s, y_train)
    plot_feature_importance(rf_model)
    print("✅ Xong Random Forest!")
    
    print("⏳ Đang huấn luyện SVM (trên dữ liệu đã ép PCA - Rất nhanh!)...")
    svm_model = train_svm(X_train_pca, y_train)
    print("✅ Xong SVM!")
    
    os.makedirs('models', exist_ok=True)
    joblib.dump(svm_model, 'models/svm_model.pkl')
    joblib.dump(rf_model, 'models/rf_model.pkl')
    joblib.dump(scaler, 'models/scaler.pkl')
    joblib.dump(pca_model, 'models/pca.pkl') # Lưu bộ nén để dùng cho dự đoán sau này
    
    print("🎉 HOÀN TẤT TẤT CẢ! Đã lưu file vào thư mục models/.")
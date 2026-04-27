# FILE: src/03_stain_normalization.py
import numpy as np
import cv2
import pandas as pd
import os
import joblib
from pathlib import Path

class MacenkoNormalizer:
    """
    Chuẩn hóa màu sắc theo phương pháp Macenko (2009) [cite: 141-143].
    Bước 1: Chuyển ảnh RGB sang OD (Optical Density)[cite: 144].
    Bước 2: SVD để tìm stain vectors (Hematoxylin và Eosin)[cite: 145].
    Bước 3: Project và rescale về tham chiếu[cite: 146].
    """
    def __init__(self):
        self.stain_matrix_target = None
        self.target_concentrations = None
        self.maxC_target = None

    def _rgb_to_od(self, img):
        img = img.astype(np.float32) + 1e-6 # [cite: 152]
        return -np.log(img / 255.0) # [cite: 153]

    def _get_stain_matrix(self, od, percentile=99):
        # Chỉ lấy các pixel có OD cao (meaningful pixels, loại bỏ background trắng) [cite: 155]
        od_hat = od[np.any(od > 0.15, axis=1)] # [cite: 156]
        
        # SVD để tìm 2 hướng chính [cite: 157-158]
        _, _, V = np.linalg.svd(od_hat, full_matrices=False)
        plane = V[:2]
        proj = od_hat @ plane.T # [cite: 160]
        
        # Góc để tìm stain vectors [cite: 161]
        angle = np.arctan2(proj[:, 1], proj[:, 0]) # [cite: 162]
        v1 = plane.T @ np.array([np.cos(np.percentile(angle, percentile)),
                                 np.sin(np.percentile(angle, percentile))]) # [cite: 163-164]
        v2 = plane.T @ np.array([np.cos(np.percentile(angle, 100-percentile)),
                                 np.sin(np.percentile(angle, 100-percentile))]) # [cite: 165-166]
                                 
        # Sắp xếp: cột đầu là Hematoxylin [cite: 167-168]
        if v1[0] > v2[0]:
            return np.array([v1/np.linalg.norm(v1), v2/np.linalg.norm(v2)]).T # [cite: 169]
        return np.array([v2/np.linalg.norm(v2), v1/np.linalg.norm(v1)]).T # [cite: 170]

    def fit(self, target_img):
        """Fit với ảnh tham chiếu (reference image) [cite: 171-172]"""
        od = self._rgb_to_od(target_img.reshape(-1, 3)) # [cite: 173]
        self.stain_matrix_target = self._get_stain_matrix(od) # [cite: 174]
        conc = np.linalg.lstsq(self.stain_matrix_target, od.T, rcond=None)[0] # [cite: 175]
        self.maxC_target = np.percentile(conc, 99, axis=1) # [cite: 176]

    def transform(self, img):
        """Chuẩn hóa một ảnh mới về không gian màu tham chiếu [cite: 177-178]"""
        h, w, _ = img.shape # [cite: 179]
        od = self._rgb_to_od(img.reshape(-1, 3)) # [cite: 180]
        stain_matrix = self._get_stain_matrix(od) # [cite: 181]
        
        conc = np.linalg.lstsq(stain_matrix, od.T, rcond=None)[0] # [cite: 182]
        maxC = np.percentile(conc, 99, axis=1) # [cite: 183]
        
        # Rescale về target [cite: 184]
        conc = conc * (self.maxC_target / (maxC + 1e-6))[:, None] # [cite: 185]
        od_norm = self.stain_matrix_target @ conc # [cite: 186]
        img_norm = np.exp(-od_norm.T) * 255 # [cite: 187]
        img_norm = np.clip(img_norm, 0, 255).astype(np.uint8) # [cite: 188]
        
        return img_norm.reshape(h, w, 3) # [cite: 189]

if __name__ == '__main__':
    print("Bắt đầu khởi tạo và huấn luyện Macenko Normalizer...")
    
    # Đọc danh sách ảnh đã tiền xử lý
    metadata_path = 'data/metadata_processed.csv'
    if not os.path.exists(metadata_path):
        print(f"❌ Lỗi: Không tìm thấy {metadata_path}. Hãy chạy 02_preprocessing.py trước.")
        exit()
        
    df = pd.read_csv(metadata_path)
    
    # Lấy ảnh đầu tiên làm ảnh tham chiếu (Reference Image)
    # Trong thực tế, bác sĩ sẽ chọn 1 ảnh nhuộm màu đẹp nhất. Ở đây ta lấy tạm ảnh index 0.
    ref_img_path = df.iloc[0]['processed_path']
    ref_img = cv2.imread(ref_img_path)
    ref_img = cv2.cvtColor(ref_img, cv2.COLOR_BGR2RGB)
    
    print(f"Đang fit normalizer với ảnh tham chiếu: {ref_img_path}")
    normalizer = MacenkoNormalizer()
    normalizer.fit(ref_img)
    
    # Lưu normalizer vào models/
    os.makedirs('models', exist_ok=True)
    joblib.dump(normalizer, 'models/macenko_normalizer.pkl')
    print("✅ Đã lưu bộ chuẩn hóa vào: models/macenko_normalizer.pkl")
    
    # Test thử transform với ảnh thứ 10 (để xem sự khác biệt)
    test_img_path = df.iloc[10]['processed_path']
    test_img = cv2.imread(test_img_path)
    test_img = cv2.cvtColor(test_img, cv2.COLOR_BGR2RGB)
    
    print(f"Đang chạy thử chuẩn hóa trên ảnh: {test_img_path}")
    normalized_img = normalizer.transform(test_img)
    
    # Lưu ảnh gốc và ảnh sau chuẩn hóa để so sánh
    os.makedirs('outputs', exist_ok=True)
    cv2.imwrite('outputs/stain_test_original.png', cv2.cvtColor(test_img, cv2.COLOR_RGB2BGR))
    cv2.imwrite('outputs/stain_test_normalized.png', cv2.cvtColor(normalized_img, cv2.COLOR_RGB2BGR))
    
    print("✅ Đã lưu ảnh test so sánh tại thư mục outputs/")
    print("Mở outputs/stain_test_original.png và outputs/stain_test_normalized.png để xem kết quả!")
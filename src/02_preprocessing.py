# FILE: src/02_preprocessing.py
import cv2
import numpy as np
import pandas as pd
import os
from pathlib import Path

# Kích thước chuẩn cho các mô hình học máy và trích xuất đặc trưng [cite: 118]
TARGET_SIZE = (224, 224) 

def resize_and_normalize(img_path, target_size=TARGET_SIZE):
    """
    Đọc ảnh -> Resize -> Normalize pixel về [0, 1] [cite: 120-122]
    """
    img = cv2.imread(str(img_path)) # [cite: 123]
    if img is None:
        raise ValueError(f"Không thể đọc ảnh tại: {img_path}")
        
    # Chuyển đổi từ không gian BGR (mặc định của OpenCV) sang RGB [cite: 124]
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Resize sử dụng INTER_AREA (tốt nhất khi thu nhỏ ảnh) [cite: 125]
    img_resized = cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)
    
    # Chuẩn hóa giá trị pixel về kiểu float32 và dải [0, 1] [cite: 126]
    img_normalized = img_resized.astype(np.float32) / 255.0
    
    return img_normalized # [cite: 127]

def save_preprocessed(img_path, output_dir):
    """
    Tiền xử lý và lưu ảnh ra thư mục đầu ra.
    """
    img = resize_and_normalize(img_path) # [cite: 129]
    
    # Convert về lại uint8 (dải 0-255) để có thể lưu thành file ảnh hợp lệ [cite: 130-131]
    img_uint8 = (img * 255).astype(np.uint8)
    
    # Tạo đường dẫn lưu ảnh (giữ nguyên tên file gốc) [cite: 132]
    out_path = Path(output_dir) / Path(img_path).name
    out_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Khi lưu bằng OpenCV, cần chuyển đổi màu từ RGB về lại BGR [cite: 133]
    cv2.imwrite(str(out_path), cv2.cvtColor(img_uint8, cv2.COLOR_RGB2BGR))
    
    return str(out_path) # [cite: 134]

if __name__ == '__main__':
    print("Bắt đầu tiền xử lý (Resize & Chuẩn hóa) toàn bộ ảnh...")
    
    metadata_path = 'data/metadata.csv'
    if not os.path.exists(metadata_path):
        print(f"❌ Lỗi: Không tìm thấy {metadata_path}. Hãy chạy 01_data_exploration.py trước.")
        exit()
        
    df = pd.read_csv(metadata_path)
    output_dir = 'data/processed'
    os.makedirs(output_dir, exist_ok=True)
    
    processed_paths = []
    total_images = len(df)
    
    print(f"Tổng số ảnh cần xử lý: {total_images}")
    print("-" * 50)
    
    # Duyệt qua từng dòng trong metadata để xử lý ảnh
    for i, row in df.iterrows():
        # In tiến độ mỗi 500 ảnh để dễ theo dõi
        if i % 500 == 0 and i > 0:
            print(f"Đang xử lý: {i}/{total_images} ảnh...")
            
        try:
            out_path = save_preprocessed(row['path'], output_dir)
            processed_paths.append(out_path)
        except Exception as e:
            print(f"⚠️ Lỗi tại ảnh {row['path']}: {e}")
            processed_paths.append(None)
            
    # Thêm cột đường dẫn ảnh đã xử lý vào DataFrame
    df['processed_path'] = processed_paths
    
    # Loại bỏ các dòng bị lỗi (nếu có)
    df = df.dropna(subset=['processed_path']) 
    
    # Lưu lại metadata mới
    df.to_csv('data/metadata_processed.csv', index=False)
    
    print("-" * 50)
    print("✅ Hoàn tất! Đã lưu toàn bộ ảnh đã xử lý vào thư mục: data/processed/")
    print("✅ Đã tạo file ánh xạ mới: data/metadata_processed.csv")
# FILE 01: KHÁM PHÁ DỮ LIỆU BREAKHIS (EDA)
import os
import cv2
import pandas as pd
from pathlib import Path

# ==========================================
# CẤU HÌNH ĐƯỜNG DẪN (Đã sửa theo VS Code của bạn)
# ==========================================
DATA_ROOT = 'data/raw/BreaKHis_v1/histology_slides/breast'
MAGNIFICATIONS = ['40X', '100X', '200X', '400X']

# ==========================================
# HÀM 1: DUYỆT TOÀN BỘ DATASET
# ==========================================
def explore_dataset(data_root):
    records = []
    data_root_path = Path(data_root)
    
    # Duyệt qua 2 nhãn: lành tính (benign) và ác tính (malignant) [cite: 90]
    for label in ['benign', 'malignant']:
        label_dir = data_root_path / label
        
        if not label_dir.exists():
            print(f"⚠️ Cảnh báo: Không tìm thấy thư mục {label_dir}")
            continue
            
        # Sử dụng rglob để tìm TẤT CẢ các file .png nằm trong thư mục này [cite: 96]
        # (Cách này an toàn hơn, không sợ bị lỗi nếu cấu trúc giải nén thiếu thư mục 'SOB')
        for img_path in label_dir.rglob('*.png'):
            mag = img_path.parent.name  # Thư mục cha trực tiếp thường là 40X, 100X... [cite: 94-96, 103]
            
            # Chỉ xử lý nếu nó nằm trong thư mục có tên trùng với độ phóng đại
            if mag in MAGNIFICATIONS:
                tumor_type = img_path.parent.parent.name # Thư mục ông là loại u [cite: 102]
                
                # Đọc ảnh để lấy kích thước (chiều cao, chiều rộng) [cite: 98, 104-105]
                img = cv2.imread(str(img_path))
                if img is not None:
                    records.append({
                        'path': str(img_path).replace('\\', '/'), # Chuẩn hóa slash cho mọi hệ điều hành [cite: 100]
                        'label': label,                           # [cite: 101]
                        'tumor_type': tumor_type,                 # [cite: 102]
                        'magnification': mag,                     # [cite: 103]
                        'height': img.shape[0],                   # [cite: 104]
                        'width': img.shape[1]                     # [cite: 105]
                    })
                    
    return pd.DataFrame(records) # [cite: 107]

if __name__ == '__main__':
    print(f"Đang quét tìm dữ liệu ảnh tại:\n{Path(DATA_ROOT).absolute()}\n")
    
    df = explore_dataset(DATA_ROOT) # [cite: 108]
    
    # Kiểm tra xem DataFrame có rỗng không để tránh lỗi KeyError
    if df.empty:
        print("❌ LỖI NGHIÊM TRỌNG: KHÔNG TÌM THẤY BẤT KỲ ẢNH NÀO!")
        print("-> Hãy kiểm tra lại xem ảnh đã được giải nén đúng vào thư mục 'data/raw/BreaKHis_v1/...' chưa.")
    else:
        print(f"✅ Đã tìm thấy tổng cộng {len(df)} ảnh hợp lệ!")
        print("-" * 50)
        print("Phân bố dữ liệu theo nhãn và độ phóng đại:")
        # Gom nhóm và in số lượng để kiểm tra [cite: 109]
        print(df.groupby(['label', 'magnification']).size())
        
        # Lưu metadata để dùng cho các bước Preprocessing sau này [cite: 110]
        os.makedirs('data', exist_ok=True)
        df.to_csv('data/metadata.csv', index=False)
        print("-" * 50)
        print("✅ Đã lưu metadata thành công vào: data/metadata.csv")
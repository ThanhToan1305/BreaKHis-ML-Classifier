# FILE: src/04_augmentation.py
import albumentations as A
import cv2
import numpy as np
import pandas as pd
import os
from pathlib import Path

def get_augmentation_pipeline():
    """
    Pipeline tăng cường dữ liệu cho ảnh histopathology [cite: 201-202].
    Lưu ý: Không dùng color jitter quá mạnh vì màu sắc mang thông tin bệnh học quan trọng! 
    """
    return A.Compose([
        A.HorizontalFlip(p=0.5),                 # Lật ngang [cite: 207]
        A.VerticalFlip(p=0.5),                   # Lật dọc [cite: 208]
        A.RandomRotate90(p=0.5),                 # Xoay 90 độ [cite: 209]
        A.Rotate(limit=15, p=0.3),               # Xoay nhẹ +/- 15 độ [cite: 210]
        A.RandomBrightnessContrast(
            brightness_limit=0.1,                # Sáng nhẹ [cite: 212]
            contrast_limit=0.1,                  # Tương phản nhẹ [cite: 213]
            p=0.3
        ),
        A.GaussNoise(p=0.2),  # Noise nhẹ [cite: 216]
        A.ElasticTransform(alpha=50, sigma=5, p=0.2),  # Biến dạng [cite: 217]
    ]) # [cite: 206-218]

def augment_dataset(metadata_df, output_dir, augment_times=2):
    """
    Augment toàn bộ dataset, đặc biệt lớp thiểu số (benign) [cite: 220-221].
    """
    augmentor = get_augmentation_pipeline() # [cite: 224]
    output_dir = Path(output_dir) # [cite: 225]
    new_records = []

    for i, row in metadata_df.iterrows():
        # Lấy ảnh đã qua tiền xử lý (resize) từ bước 02
        img_path = row['processed_path']
        img = cv2.imread(img_path)
        if img is None:
            continue
            
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) # [cite: 229]

        # 1. Luôn lưu lại thông tin của ảnh gốc vào danh sách [cite: 230-231]
        orig_rec = row.to_dict()
        orig_rec['aug_path'] = img_path # Ảnh gốc thì dùng luôn đường dẫn cũ
        orig_rec['is_augmented'] = False
        new_records.append(orig_rec)

        # 2. Augment nhiều hơn cho lớp thiểu số (Benign x2, Malignant x1) [cite: 232-233]
        n_aug = augment_times * 2 if row['label'] == 'benign' else augment_times
        
        for j in range(n_aug): # [cite: 234]
            augmented = augmentor(image=img)['image'] # [cite: 235]
            
            # Tạo tên file mới và đường dẫn lưu [cite: 236-237]
            out_name = f"aug{j}_{Path(img_path).name}" 
            out_path = output_dir / row['label'] / out_name 
            out_path.parent.mkdir(parents=True, exist_ok=True) # [cite: 238]
            
            # Lưu ảnh augmented [cite: 239-240]
            cv2.imwrite(str(out_path), cv2.cvtColor(augmented, cv2.COLOR_RGB2BGR))
            
            # Cập nhật thông tin bản ghi mới [cite: 241-244]
            new_rec = row.to_dict()
            new_rec['aug_path'] = str(out_path).replace('\\', '/')
            new_rec['is_augmented'] = True
            new_records.append(new_rec)

    return pd.DataFrame(new_records) # [cite: 245]

if __name__ == '__main__':
    print("Bắt đầu tăng cường dữ liệu (Data Augmentation)...")
    
    metadata_path = 'data/metadata_processed.csv'
    if not os.path.exists(metadata_path):
        print(f"❌ Lỗi: Không tìm thấy {metadata_path}. Hãy chạy 02_preprocessing.py trước.")
        exit()
        
    df = pd.read_csv(metadata_path)
    output_dir = 'data/augmented'
    
    print(f"Phân bố ban đầu: \n{df['label'].value_counts()}\n")
    
    # Thực hiện Augment. Tham số augment_times=1 (Benign sẽ được x2, Malignant x1)
    # Tùy sức mạnh máy tính, bạn có thể tăng augment_times lên.
    df_augmented = augment_dataset(df, output_dir, augment_times=1)
    
    print("-" * 50)
    print("✅ Hoàn tất tăng cường dữ liệu!")
    print(f"Phân bố sau khi Augment: \n{df_augmented['label'].value_counts()}")
    
    # Lưu metadata mới
    df_augmented.to_csv('data/metadata_augmented.csv', index=False)
    print("✅ Đã lưu file ánh xạ mới: data/metadata_augmented.csv")
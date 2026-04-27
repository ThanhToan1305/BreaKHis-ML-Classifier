# FILE: src/07_evaluation.py
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc, accuracy_score

# ==========================================
# HÀM ĐÁNH GIÁ VÀ VẼ BIỂU ĐỒ
# ==========================================
def evaluate_model(model, X_test, y_test, model_name='Model'):
    """Đánh giá toàn diện mô hình: Accuracy, Confusion Matrix, ROC Curve [cite: 489-490]."""
    
    # Dự đoán nhãn và xác suất [cite: 491-492]
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    # 1. In báo cáo Classification Report [cite: 493-495]
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=['Benign (Lành tính)', 'Malignant (Ác tính)'])
    
    print(f'\n' + '='*50)
    print(f' BÁO CÁO KẾT QUẢ: {model_name}')
    print('='*50)
    print(f'Accuracy Tổng thể: {acc:.4f}')
    print(report)

    os.makedirs('outputs', exist_ok=True)

    # 2. Vẽ Ma trận nhầm lẫn (Confusion Matrix) [cite: 499-509]
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Benign', 'Malignant'],
                yticklabels=['Benign', 'Malignant'])
    plt.title(f'Confusion Matrix - {model_name}')
    plt.ylabel('Thực tế (Actual)')
    plt.xlabel('Dự đoán (Predicted)')
    plt.tight_layout()
    plt.savefig(f'outputs/cm_{model_name.lower().replace(" ", "_")}.png', dpi=150)
    plt.close()

    # 3. Vẽ đường ROC và tính AUC [cite: 510-522]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'AUC = {roc_auc:.3f}')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--') # Baseline
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Tỷ lệ Dương tính giả (False Positive Rate)')
    plt.ylabel('Tỷ lệ Dương tính thật (Recall / Sensitivity)')
    plt.title(f'Đường cong ROC - {model_name}')
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(f'outputs/roc_{model_name.lower().replace(" ", "_")}.png', dpi=150)
    plt.close()
    
    return acc, roc_auc

# ==========================================
# THỰC THI CHÍNH
# ==========================================
if __name__ == '__main__':
    print("▶️ BẮT ĐẦU ĐÁNH GIÁ HIỆU SUẤT MÔ HÌNH...")
    
    # Đường dẫn file dữ liệu Test
    X_test_scaled_path = 'data/features/test_X_scaled.npy'
    X_test_pca_path = 'data/features/test_X_pca.npy'
    y_test_path = 'data/features/test_y.npy'
    
    # Đường dẫn file Models
    svm_path = 'models/svm_model.pkl'
    rf_path = 'models/rf_model.pkl'
    
    # Kiểm tra sự tồn tại của file
    if not (os.path.exists(X_test_scaled_path) and os.path.exists(svm_path)):
        print("❌ Lỗi: Không tìm thấy dữ liệu test hoặc mô hình. Hãy chạy file 06_train_model.py trước.")
        exit()

    # Tải dữ liệu test
    X_test_scaled = np.load(X_test_scaled_path)
    X_test_pca = np.load(X_test_pca_path)
    y_test = np.load(y_test_path)
    
    print(f"✅ Đã tải {len(y_test)} mẫu ảnh (từ tập Test) để làm bài kiểm tra.")
    
    # Tải các mô hình đã huấn luyện
    print("⏳ Đang tải các mô hình AI từ thư mục models/...")
    svm_model = joblib.load(svm_path)
    rf_model = joblib.load(rf_path)
    
    # Đánh giá Random Forest (sử dụng đặc trưng nguyên bản)
    evaluate_model(rf_model, X_test_scaled, y_test, model_name='Random Forest')
    
    # Đánh giá SVM (sử dụng đặc trưng đã ép PCA)
    evaluate_model(svm_model, X_test_pca, y_test, model_name='SVM')
    
    print("\n🎉 HOÀN TẤT ĐÁNH GIÁ!")
    print("✅ Các biểu đồ trực quan (Confusion Matrix và ROC Curve) đã được lưu thành công vào thư mục outputs/")
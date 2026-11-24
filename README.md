# Machine Learning & Explainable AI for Predicting Hydroxyl Radical ($\text{HO}^\bullet$) Reaction Kinetics

**Đề tài:** Ứng dụng học máy trong dự đoán động học phản ứng phân hủy các chất độc hại hữu cơ với gốc hydroxyl  
**Phiên bản:** `v1.0` (Baseline End-to-End Pipeline: Stages 1–6)  
**Tác giả:** Nguyễn Công Chung (MSV: 22AD004 — Khoa Khoa học Máy tính, VKU)  
**Giảng viên hướng dẫn:** TS. Nguyễn Văn Bình

---

## Cấu trúc Thư mục

```text
.
├── code/
│   ├── build_crawled_dataset.py           # Giai đoạn 1: Tích hợp & chuẩn hóa 2,023 chất (3,975 bản ghi)
│   ├── prepare_train_data.py              # Giai đoạn 1: Xuất bộ dữ liệu sạch data_train_ML.xlsx
│   ├── stage2_eda_and_features.py         # Giai đoạn 2: EDA & Trích xuất đặc trưng (ECFP, CountFP, MACCS, 20 RDKit 2D)
│   ├── stage3_model_training_optuna.py    # Giai đoạn 3: Huấn luyện (RF, SVR, DNN, XGBoost, Ensemble), Optuna & 5-Fold CV
│   ├── stage4_applicability_domain.py     # Giai đoạn 4: Miền áp dụng (Williams Plot & Tanimoto Similarity - OECD)
│   ├── stage5_shap_mechanistic_xai.py     # Giai đoạn 5: Explainable AI (TreeSHAP, GradientSHAP & 2D Atomic Maps)
│   ├── stage6_cec_screening_and_pipeline.py # Giai đoạn 6: Sàng lọc 35 chất ô nhiễm mới nổi (CECs) & thời gian bán hủy AOPs
│   └── run_full_pipeline.py               # Trình điều phối chạy toàn bộ pipeline (Stage 2 -> Stage 6)
├── data/
│   ├── crawled_kOH_dataset.xlsx           # Bộ dữ liệu tổng hợp đầy đủ (5 sheets)
│   ├── data_train_ML.xlsx                 # Tập huấn luyện chuẩn hóa (Compound_Level_2023 & Condition_Level_3900)
│   ├── raw_zhong_2021_mmc1.xlsx           # Dữ liệu gốc Zhong et al. (2021, CEJ)
│   └── README_DATASET.md                  # Báo cáo chi tiết nguồn dữ liệu & công thức Eyring
├── results/
│   ├── PIPELINE_REPORT.md                 # Báo cáo tổng hợp kết quả thực nghiệm v1.0
│   ├── figures/                           # 9 biểu đồ khoa học độ phân giải cao (fig1 -> fig9)
│   ├── tables/                            # 9 bảng kết quả Excel & JSON tối ưu siêu tham số
│   ├── models/                            # Các mô hình đã huấn luyện (XGBoost JSON, PyTorch DNN .pt)
│   └── features_cache/                    # Ma trận đặc trưng nén (.npz)
└── requirements.txt
```

---

## Hướng dẫn Cài đặt & Chạy Pipeline

### 1. Cài đặt môi trường (Hỗ trợ CPU & GPU NVIDIA CUDA)
```bash
pip install -r requirements.txt

# Nếu sử dụng GPU NVIDIA (khuyến nghị cho PyTorch DNN & XGBoost):
pip uninstall -y torch torchvision torchaudio
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
```

### 2. Chạy toàn bộ Pipeline (Stage 2 → Stage 6)
```bash
python code/run_full_pipeline.py
```

---

## Tóm tắt Kết quả Phiên bản `v1.0`

| Bài toán / Tập dữ liệu | Mô hình tối ưu | Train $R^2$ | Test $R^2$ | Test RMSE | Test MAE |
| :--- | :--- | :---: | :---: | :---: | :---: |
| $\log k_{\text{OH}}$ (`Compound_Level_2023`, $n = 2,023$) | XGBoost (Optuna) | 0.9617 | **0.7825** | **0.2778** | **0.1915** |
| $\log k_{\text{OH}}$ (`Compound_Level_2023`, $n = 2,023$) | Hybrid Ensemble (XGB+DNN) | 0.9525 | **0.7763** | **0.2818** | **0.2008** |
| $\Delta G^\ddagger$ (`Compound_Level_2023`, kcal/mol) | Hybrid Ensemble (XGB+DNN) | 0.9709 | **0.7921** | **0.3710** | **0.2605** |
| $\log k_{\text{OH}}$ (`Condition_Level_3900`, $\text{SMILES}+\text{pH}+T$) | Hybrid Ensemble | 0.9795 | **0.8032** | **0.3095** | **0.1846** |

Xem chi tiết toàn bộ phân tích tại [results/PIPELINE_REPORT.md](results/PIPELINE_REPORT.md).

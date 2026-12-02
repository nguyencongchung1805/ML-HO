# Machine Learning & Explainable AI for Predicting Hydroxyl Radical ($\text{HO}^\bullet$) Reaction Kinetics

**Đề tài:** Ứng dụng học máy trong dự đoán động học phản ứng phân hủy các chất độc hại hữu cơ với gốc hydroxyl  
**Phiên bản:** `v2.0` (Scientific Rigor Upgrade — GPU Optuna, Zero-Leakage Validation, OECD Y-Randomization & Cross-Architecture SHAP)  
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
│   ├── PIPELINE_REPORT.md                 # Báo cáo tổng hợp kết quả thực nghiệm v2.0
│   ├── figures/                           # 12 biểu đồ khoa học độ phân giải cao (fig1 -> fig12)
│   ├── tables/                            # 12 bảng kết quả Excel & JSON tối ưu siêu tham số
│   ├── models/                            # Các mô hình đã huấn luyện (XGBoost JSON, PyTorch DNN .pt)
│   └── features_cache/                    # Ma trận đặc trưng nén (.npz)
├── ML_HO_Kinetics_Full_Pipeline_v2.ipynb  # Jupyter Notebook tổng hợp toàn bộ quy trình & công cụ dự đoán trực tiếp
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

## Tóm tắt Kết quả Phiên bản `v2.0` (GPU RTX 3050 — Zero-Leakage Validated)

| Bài toán / Tập dữ liệu | Mô hình tối ưu | Train $R^2$ | Test $R^2$ | Test RMSE | Test MAE |
| :--- | :--- | :---: | :---: | :---: | :---: |
| $\log k_{\text{OH}}$ (`Compound_Level_2023`, $n = 2,023$) | Deep Neural Network (DNN - Optuna 30t) | 0.9722 | **0.7123** | **0.3195** | **0.2360** |
| $\log k_{\text{OH}}$ (`Compound_Level_2023`, $n = 2,023$) | XGBoost (Optuna 100t) | 0.9770 | **0.7829** | **0.2776** | **0.1909** |
| $\log k_{\text{OH}}$ (`Compound_Level_2023`, $n = 2,023$) | Hybrid Ensemble (XGB+DNN, $w=0.625$) | 0.9838 | **0.7806** | **0.2790** | **0.1932** |
| $\log k_{\text{OH}}$ (`Bemis-Murcko Scaffold Split`, 0% Ring Overlap) | Hybrid Ensemble (XGB+DNN) | 0.9830 | **0.5387** | **0.5613** | **0.3696** |
| $\Delta G^\ddagger$ (`Compound_Level_2023`, kcal/mol) | Hybrid Ensemble (XGB+DNN) | 0.9792 | **0.7816** | **0.3804** | **0.2681** |
| $\log k_{\text{OH}}$ (`Condition_Level_3900`, **Zero-Leakage GroupSplit**) | Hybrid Ensemble (Unseen Compounds) | 0.9545 | **0.7386** | **0.3488** | **0.2477** |
| $\log k_{\text{OH}}$ (`Condition_Level_3900`, pH/T Interpolation) | Hybrid Ensemble (Interpolation) | 0.9784 | **0.8003** | **0.3117** | **0.1878** |
| $\log k_{\text{OH}}$ (35 Unseen CECs — **0% Leakage 14-char InChIKey**) | Hybrid Ensemble (External Refit) | — | **0.7161** | **0.3317** | **0.1845** |

- **Tỷ lệ dự đoán trong khoảng $\pm 0.3$ / $\pm 0.5$ log units:** XGBoost **`80.89% / 92.00%`**, Hybrid Ensemble **`79.56% / 90.22%`** (Hold-Out Test); **`88.57% / 94.29%`** (35 Unseen CECs); **`57.92% / 75.74%`** (Bemis-Murcko Scaffold Split).
- **Lọc đặc trưng chống đa cộng tuyến ($|r| \le 0.90$, bit occupancy $\ge 1\%$, giảm 83.6% chiều: $5,263 \to 862$):** XGBoost (862d) đạt `Val R² = 0.7110, Test R² = 0.7737, ±0.3 log = 81.8%`; Compact Funnel MLP (512→256→128) đạt `Test R² = 0.6486, ±0.5 log = 84.0%`.
- **OECD Y-Randomization (30 shuffles):** $R^2_{\text{rand}} = 0.0070$, Todeschini **$cR_p^2 = 0.7794 > 0.50$ (PASS)**.
- **OECD Williams Plot (chuẩn hóa OOF CV $\sigma = 0.4101$):** Test AD Coverage = **`94.67%`** (Inside AD RMSE `0.2744` vs. Outside AD RMSE `0.3517`).
- **Cross-Architecture SHAP (TreeSHAP vs. GradientSHAP):** Prediction-Shift Pearson **$r = 0.908$**, Per-Molecule SHAP Vector Cosine Similarity **mean $= 0.438$** (median $= 0.444$).

Xem chi tiết toàn bộ phân tích và 14 biểu đồ khoa học tại [results/PIPELINE_REPORT.md](results/PIPELINE_REPORT.md).

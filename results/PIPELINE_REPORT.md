# Báo Cáo Tổng Hợp Kết Quả Pipeline Nghiên Cứu Học Máy Dự Đoán Động Học Phản Ứng Gốc Hydroxyl ($\text{HO}^\bullet$) — Phiên Bản `v2.0`

**Đề tài:** Ứng dụng học máy trong dự đoán động học phản ứng phân hủy các chất độc hại hữu cơ với gốc hydroxyl  
**Phiên bản:** `v2.0` (*Scientific Rigor Upgrade — Zero-Leakage, GPU Optuna, OECD Y-Randomization & Cross-Architecture SHAP*)  
**Sinh viên thực hiện:** Nguyễn Công Chung (MSV: 22AD004)  
**Giảng viên hướng dẫn:** TS. Nguyễn Văn Bình  
**Phần cứng huấn luyện:** NVIDIA GeForce RTX 3050 Laptop GPU (`PyTorch 2.14.1+cu126` & `XGBoost 3.2.0 CUDA`)

---

## 1. Các Nâng Cấp Khoa Học Cốt Lõi Của Phiên Bản `v2.0`

1. **Tối ưu siêu tham số quy mô đầy đủ bằng Optuna TPE trên GPU:**
   - **XGBoost:** `100 trials` (`tree_method="hist", device="cuda"`).
   - **Deep Neural Network (DNN):** `30 trials` trên PyTorch CUDA — nâng hiệu năng đơn lẻ của DNN từ `Test R² = 0.5923` (v1.0) lên **`Test R² = 0.7123, RMSE = 0.3195, MAE = 0.2360`**.
2. **Báo cáo song song 2 chuẩn Thẩm định chéo 5-Fold CV:**
   - **Full 5-Fold Stratified CV trên toàn bộ 2,023 chất (100% Out-of-Fold, không lọc mẫu):** `OOF R² = 0.6309, RMSE = 0.4100, MAE = 0.2735`.
   - **Golbraikh-Tropsha Diversity 5-Fold CV (chuẩn Zhong et al. 2021):** Trung bình `Test R² = 0.7441, RMSE = 0.2905, MAE = 0.2043` (Fold 4 đạt `R² = 0.8663`).
3. **Loại bỏ rò rỉ hợp chất (Zero-Leakage) trên tập Đa điều kiện (`Condition_Level_3900`):**
   - Áp dụng `GroupShuffleSplit` theo `Canonical_SMILES` (**0% trùng hợp chất** giữa Train và Test): đạt **`Test R² = 0.7386, RMSE = 0.3488, MAE = 0.2477`**.
   - Kịch bản nội suy điều kiện pH/Nhiệt độ (Record-level Split): đạt **`Test R² = 0.8003, RMSE = 0.3117, MAE = 0.1878`**.
4. **Kiểm định OECD Y-Randomization (30 lượt xáo trộn nhãn $y$):**
   - $R^2_{\text{rand}} = 0.0070 \ll R^2_{\text{model}} = 0.7829$; chỉ số Todeschini **$cR_p^2 = 0.7794 \gg 0.50$ (PASS)** — khẳng định mô hình không học tương quan ngẫu nhiên.
5. **Hoàn thiện hệ thống Explainable AI (SHAP):**
   - Bổ sung **Local SHAP Waterfall Plots** (`fig10_shap_waterfall_local.png`) giải thích chi tiết $E[f(x)] \to f(x)$ cho 4 phân tử đối lập cơ chế (Phenol, Nitrobenzene, Ibuprofen, Chloroform).
   - Bổ sung **Đối chiếu TreeSHAP (XGBoost) vs. GradientSHAP (DNN)** (`fig11_shap_xgb_vs_dnn_comparison.png`): tương quan đóng góp cấp phân tử đạt **Pearson $r = 0.909$**, chứng minh tính bất biến theo thuật toán (*implementation invariance*).
6. **Kiểm định Ngoại suy Độc lập 0% Rò rỉ cho 35 Chất Ô nhiễm Mới nổi (CECs):**
   - Loại bỏ hoàn toàn 31 chất trùng lặp khỏi tập huấn luyện (`1,992` hợp chất sạch, `0/35 CECs in Training`).
   - Kết quả ngoại suy thực tế trên 35 chất chưa từng thấy: **$\text{External } R^2 = 0.6750$, $\text{RMSE} = 0.3550$, $\text{MAE} = 0.2007\ \text{log units}$**, **$100\%$ nằm trong Miền áp dụng (Inside AD)**.

---

## 2. Bảng Đối Chuẩn Hiệu Năng Toàn Diện (`v2.0`)

| Bài toán / Biến mục tiêu | Chế độ phân chia | Mô hình Học máy | Train $R^2$ | Val $R^2$ | Test $R^2$ | Test RMSE | Test MAE |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| $\log k_{\text{OH}}$ ($\text{M}^{-1}\text{s}^{-1}$) | Diversity Split ($n = 2,023$) | Random Forest (RF) | 0.9029 | 0.6570 | 0.7487 | 0.2986 | 0.2009 |
| $\log k_{\text{OH}}$ ($\text{M}^{-1}\text{s}^{-1}$) | Diversity Split ($n = 2,023$) | SVR (RBF Kernel) | 0.9364 | 0.6582 | 0.7533 | 0.2958 | 0.2125 |
| $\log k_{\text{OH}}$ ($\text{M}^{-1}\text{s}^{-1}$) | Diversity Split ($n = 2,023$) | Deep Neural Network (DNN - Optuna 30t) | 0.9722 | 0.6630 | **0.7123** | **0.3195** | **0.2360** |
| $\log k_{\text{OH}}$ ($\text{M}^{-1}\text{s}^{-1}$) | Diversity Split ($n = 2,023$) | **XGBoost (Optuna 100t)** | **0.9770** | **0.6971** | **0.7829** | **0.2776** | **0.1909** |
| $\log k_{\text{OH}}$ ($\text{M}^{-1}\text{s}^{-1}$) | Diversity Split ($n = 2,023$) | **Hybrid Ensemble (XGB+DNN, $w=0.625$)** | **0.9838** | **0.7136** | **0.7806** | **0.2790** | **0.1932** |
| $\Delta G^\ddagger$ ($\text{kcal/mol}$) | Diversity Split ($n = 2,023$) | **Hybrid Ensemble (XGB+DNN)** | **0.9792** | **0.7206** | **0.7816** | **0.3804** | **0.2681** |
| $\log k_{\text{OH}}$ ($\text{SMILES}+\text{pH}+T$) | **Zero-Leakage GroupSplit ($n = 3,900$)** | **Hybrid Ensemble (Unseen Compounds)** | **0.9545** | 0.5701 | **0.7386** | **0.3488** | **0.2477** |
| $\log k_{\text{OH}}$ ($\text{SMILES}+\text{pH}+T$) | Record-Level Interpolation ($n = 3,900$) | **Hybrid Ensemble (pH/T Interpolation)** | **0.9784** | **0.8307** | **0.8003** | **0.3117** | **0.1878** |
| $\log k_{\text{OH}}$ (35 Unseen CECs) | **Zero-Leakage External (0/35 in Train)** | **Hybrid Ensemble (External Refit)** | — | — | **0.6750** | **0.3550** | **0.2007** |

---

## 3. Danh Mục 12 Biểu Đồ Khoa Học (`results/figures/`)

1. `fig1_eda_distributions.png` — Phân bố thống kê $\log k_{\text{OH}}$, $\Delta G^\ddagger$, $\text{MW}$, $\text{pH}$, $T$ và Boxplot theo nhóm chức.
2. `fig2_chemical_space_projection.png` — Không gian hóa học 2D (PCA & t-SNE).
3. `fig3_descriptor_correlation.png` — Ma trận tương quan Pearson 20 chỉ số RDKit 2D và biến mục tiêu.
4. `fig4_model_comparison_and_scatter.png` — Parity Plots ($\log k_{\text{OH}}$, $\Delta G^\ddagger$, Multi-Condition Zero-Leakage) & Đối chuẩn 5 mô hình.
5. `fig5_williams_plot_AD.png` — Biểu đồ Williams Plot xác lập Miền áp dụng ($h^* = 0.0589, \pm 3\sigma$).
6. `fig6_tanimoto_AD_analysis.png` — Phân bố độ tương đồng Tanimoto (Top-5 k-NN) và MAE theo vùng tương đồng.
7. `fig7_shap_global_beeswarm_bar.png` — Global SHAP Bar & Beeswarm của Top 20 đặc trưng cấu trúc/hóa lý.
8. `fig8_shap_2d_reactive_sites.png` — Bản đồ nhiệt vị trí phản ứng 2D cấp độ nguyên tử trên 8 phân tử tiêu biểu.
9. `fig9_cec_screening_halflife.png` — Kiểm định ngoại suy 0% rò rỉ & thời gian bán hủy AOPs ($t_{1/2}$) cho 35 chất CECs.
10. `fig10_shap_waterfall_local.png` — **NEW (v2.0):** Local SHAP Waterfall ($E[f(x)] \to f(x)$) cho Phenol, Nitrobenzene, Ibuprofen, Chloroform.
11. `fig11_shap_xgb_vs_dnn_comparison.png` — **NEW (v2.0):** Đối chiếu cơ chế TreeSHAP (XGBoost) vs. GradientSHAP (DNN) ($r = 0.909$).
12. `fig12_y_randomization_test.png` — **NEW (v2.0):** Biểu đồ kiểm định OECD Y-Randomization (30 lượt, $cR_p^2 = 0.7794$).

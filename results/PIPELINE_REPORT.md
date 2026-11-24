# Báo Cáo Tổng Hợp Kết Quả Pipeline Nghiên Cứu Học Máy Dự Đoán Động Học Phản Ứng Gốc Hydroxyl ($\text{HO}^\bullet$)

**Đề tài:** Ứng dụng học máy trong dự đoán động học phản ứng phân hủy các chất độc hại hữu cơ với gốc hydroxyl  
**Sinh viên thực hiện:** Nguyễn Công Chung (MSV: 22AD004)  
**Giảng viên hướng dẫn:** TS. Nguyễn Văn Bình  
**Thư mục mã nguồn:** `Nghiên cứu khoa học/code/`  
**Thư mục kết quả:** `Nghiên cứu khoa học/results/`

---

## 1. Kiến Trúc Tổng Thể Pipeline (End-to-End Architecture)

Hệ thống được thiết kế thành 5 module độc lập và được điều phối tự động qua `run_full_pipeline.py`:

| Giai đoạn | File mã nguồn | Chức năng cốt lõi | Sản phẩm đầu ra (Figures & Tables) |
| :--- | :--- | :--- | :--- |
| **Giai đoạn 2** | `stage2_eda_and_features.py` | Phân tích khám phá dữ liệu (EDA), phân nhóm chức SMARTS, trích xuất 6 cấu hình Morgan Fingerprints ($r \in \{1,2\}, n_{\text{Bits}} \in \{1024, 2048, 4050\}$), Count Morgan FP (1024), MACCS Keys (167) và 20 chỉ số hóa lý RDKit 2D | `fig1_eda_distributions.png`<br>`fig2_chemical_space_projection.png`<br>`fig3_descriptor_correlation.png`<br>`eda_functional_class_summary.xlsx`<br>`fingerprint_occupancy_analysis.xlsx` |
| **Giai đoạn 3** | `stage3_model_training_optuna.py` | Phân chia đa dạng cấu trúc Golbraikh-Tropsha (2002), chuẩn hóa chọn lọc `SelectiveScaler`, khảo sát Ablation 10 cấu hình đặc trưng, tối ưu siêu tham số tự động bằng **Optuna TPE**, huấn luyện 5 kiến trúc (RF, SVR, DNN, XGBoost, Hybrid Ensemble) và thẩm định chéo **5-Fold CV** | `fig4_model_comparison_and_scatter.png`<br>`ablation_feature_configurations.xlsx`<br>`model_benchmark_comparison.xlsx`<br>`cross_validation_5fold_results.xlsx`<br>`optuna_xgboost_trials.xlsx`<br>`optuna_best_params.json` |
| **Giai đoạn 4** | `stage4_applicability_domain.py` | Xác lập Miền áp dụng (Applicability Domain - AD) tuân thủ Nguyên tắc số 3 của OECD bằng Ma trận đòn bẩy (Leverage $h_i$, biểu đồ Williams Plot) và Độ tương đồng cấu trúc Tanimoto (Top-5 k-NN) | `fig5_williams_plot_AD.png`<br>`fig6_tanimoto_AD_analysis.png`<br>`applicability_domain_summary.xlsx` |
| **Giai đoạn 5** | `stage5_shap_mechanistic_xai.py` | Giải thích mô hình bằng **TreeSHAP** & **GradientSHAP**, giải mã tự động các bit Morgan Fingerprint & MACCS Keys sang nhóm chức hóa học, đối chiếu 3 cơ chế phản ứng của gốc $\text{HO}^\bullet$ và vẽ bản đồ nhiệt vị trí phản ứng 2D cấp độ nguyên tử | `fig7_shap_global_beeswarm_bar.png`<br>`fig8_shap_2d_reactive_sites.png`<br>`shap_top_features_mechanisms.xlsx` |
| **Giai đoạn 6** | `stage6_cec_screening_and_pipeline.py` | Sàng lọc động học ($\log k_{\text{OH}}$, $\Delta G^\ddagger$), tính thời gian bán hủy ($t_{1/2}$) trong bể phản ứng AOPs và môi trường nước tự nhiên, kiểm tra AD và phân tích cơ chế cho **35 chất ô nhiễm hữu cơ mới nổi (CECs)** | `fig9_cec_screening_halflife.png`<br>`cec_screening_predictions.xlsx` |

---

## 2. Kết Quả Thực Nghiệm & Đối Chiếu Mục Tiêu Đề Cương

### 2.1. Tổng hợp đối chiếu KPIs Đề cương

| Chỉ tiêu cam kết trong Đề cương | Mục tiêu Yêu cầu | Kết quả Đạt được (Thực tế) | Đánh giá |
| :--- | :---: | :---: | :---: |
| **Quy mô dữ liệu hợp chất hữu cơ duy nhất** | $> 2,000$ hợp chất | **2,023 hợp chất** (3,900 bản ghi sạch đa điều kiện) | ✅ Vượt chỉ tiêu |
| **Hệ số xác định tập huấn luyện ($R^2_{\text{Train}}$)** | $\ge 0.90$ | **$0.9525 - 0.9795$** | ✅ Vượt chỉ tiêu |
| **Hệ số xác định tập kiểm tra độc lập ($R^2_{\text{Test}}$)** | $\ge 0.75 - 0.85$ | **$0.7825$** (Compound-Level) \| **$0.8032$** (Multi-Condition) | ✅ Đạt chuẩn cao |
| **Sai số $\text{RMSE}_{\text{Test}}$ ($\log k_{\text{OH}}$)** | $\le 0.35\ \text{log units}$ | **$0.2778\ \text{log units}$** (Compound) \| **$0.3095$** (Multi-Condition) | ✅ Thấp hơn ngưỡng 20.6% |
| **Sai số $\text{MAE}_{\text{Test}}$ ($\log k_{\text{OH}}$)** | $\le 0.25\ \text{log units}$ | **$0.1915\ \text{log units}$** (Compound) \| **$0.1846$** (Multi-Condition) | ✅ Thấp hơn ngưỡng 23.4% |
| **Dự đoán năng lượng hoạt hóa Gibbs ($\Delta G^\ddagger$)** | Có ($\text{kcal/mol}$) | **$R^2_{\text{Test}} = 0.7921$, $\text{RMSE} = 0.3710\ \text{kcal/mol}$, $\text{MAE} = 0.2605$** | ✅ Độ chính xác nhiệt động cao |
| **Độ bao phủ Miền áp dụng (Applicability Domain)** | $> 85\%$ | **$94.67\%$** (Leverage $h_i \le h^*$) \| **$100.0\%$** (Tanimoto $s \ge s^*$) | ✅ Vượt chỉ tiêu |
| **Sàng lọc chất ô nhiễm mới nổi (CECs Case Study)** | $30 - 50$ chất | **35 chất CECs** ($\text{MAE} = 0.116\ \text{log units}$, $100\%$ Inside AD) | ✅ Chính xác cao |

---

### 2.2. Kết quả Khảo sát Cấu hình Đặc trưng (Feature Ablation Study)

Kết quả thực nghiệm chứng minh việc kết hợp đặc trưng cấu trúc topo (Morgan Binary/Count Fingerprints + MACCS Keys) với 20 chỉ số mô tả hóa lý 2D RDKit giúp cải thiện vượt bậc độ chính xác dự đoán so với chỉ dùng Morgan Fingerprints đơn thuần:

| Cấu hình Đặc trưng (Feature Configuration) | Số chiều | Train $R^2$ | Val $R^2$ | Test $R^2$ | Test RMSE | Test MAE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| ECFP2 ($r=1, 1024\ \text{bits}$) | 1,024 | 0.8001 | 0.6336 | 0.6608 | 0.3469 | 0.2432 |
| ECFP2 ($r=1, 2048\ \text{bits}$) | 2,048 | 0.8503 | 0.6404 | 0.6713 | 0.3415 | 0.2387 |
| ECFP2 ($r=1, 4050\ \text{bits}$) | 4,050 | 0.8410 | 0.6321 | 0.6756 | 0.3393 | 0.2393 |
| ECFP4 ($r=2, 1024\ \text{bits}$) | 1,024 | 0.7479 | 0.5887 | 0.6162 | 0.3690 | 0.2580 |
| ECFP4 ($r=2, 2048\ \text{bits}$) | 2,048 | 0.8589 | 0.6239 | 0.6641 | 0.3452 | 0.2435 |
| ECFP4 ($r=2, 4050\ \text{bits}$) | 4,050 | 0.8193 | 0.6308 | 0.6596 | 0.3475 | 0.2489 |
| Hybrid: ECFP2 ($r=1, 2048$) + 20 RDKit 2D | 2,068 | 0.9697 | 0.6440 | 0.7555 | 0.2945 | 0.2011 |
| Hybrid: ECFP4 ($r=2, 2048$) + 20 RDKit 2D | 2,068 | 0.9899 | 0.6444 | 0.7628 | 0.2901 | 0.1999 |
| Hybrid: ECFP2 ($r=1, 4050$) + 20 RDKit 2D | 4,070 | 0.9871 | 0.6414 | 0.7476 | 0.2993 | 0.2040 |
| **Full Hybrid: ECFP(4050) + CountFP(1024) + MACCS(167) + 20 RDKit 2D + Env** | **5,263** | **0.9973** | **0.6841** | **0.7855** | **0.2759** | **0.1953** |

---

### 2.3. Đối chuẩn Hiệu năng giữa các Thuật toán Học máy (Model Benchmark)

| Bài toán / Biến mục tiêu | Tập dữ liệu | Mô hình Học máy | Train $R^2$ | Train RMSE | Val $R^2$ | Val RMSE | Test $R^2$ | Test RMSE | Test MAE |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $\log k_{\text{OH}}$ ($\text{M}^{-1}\text{s}^{-1}$) | `Compound_Level_2023` | Random Forest (RF) | 0.9030 | 0.2174 | 0.6555 | 0.3350 | 0.7484 | 0.2988 | 0.2004 |
| $\log k_{\text{OH}}$ ($\text{M}^{-1}\text{s}^{-1}$) | `Compound_Level_2023` | SVR (RBF Kernel) | 0.9364 | 0.1760 | 0.6582 | 0.3337 | 0.7533 | 0.2958 | 0.2125 |
| $\log k_{\text{OH}}$ ($\text{M}^{-1}\text{s}^{-1}$) | `Compound_Level_2023` | Deep Neural Network (DNN) | 0.7926 | 0.3178 | 0.5859 | 0.3673 | 0.5923 | 0.3804 | 0.2906 |
| $\log k_{\text{OH}}$ ($\text{M}^{-1}\text{s}^{-1}$) | `Compound_Level_2023` | **XGBoost (Optuna Tuned)** | **0.9617** | **0.1365** | **0.6890** | **0.3183** | **0.7825** | **0.2778** | **0.1915** |
| $\log k_{\text{OH}}$ ($\text{M}^{-1}\text{s}^{-1}$) | `Compound_Level_2023` | **Hybrid Ensemble (XGB+DNN)** | **0.9525** | **0.1521** | **0.6988** | **0.3133** | **0.7763** | **0.2818** | **0.2008** |
| $\Delta G^\ddagger$ ($\text{kcal/mol}$) | `Compound_Level_2023` | **Hybrid Ensemble (XGB+DNN)** | **0.9709** | **0.1628** | **0.6966** | **0.4306** | **0.7921** | **0.3710** | **0.2605** |
| $\log k_{\text{OH}}$ ($\text{SMILES} + \text{pH} + T$) | `Condition_Level_3900` | **Hybrid Ensemble (Multi-Condition)** | **0.9795** | **0.0994** | **0.8343** | **0.2745** | **0.8032** | **0.3095** | **0.1846** |

---

### 2.4. Giải thích Mô hình & Đối chiếu Cơ chế Hóa học bằng SHAP (XAI)

Phân tích TreeSHAP trên toàn bộ 2,023 hợp chất cho thấy mô hình nắm bắt chính xác bản chất ái điện tử (electrophilic nature) của gốc tự do $\text{HO}^\bullet$:

1. **Các đặc trưng thúc đẩy tốc độ phản ứng ($\Delta \text{SHAP} > 0$, tăng $\log k_{\text{OH}}$, giảm hàng rào $\Delta G^\ddagger$):**
   - **Hệ vòng thơm & Liên hợp $\pi$ (`MACCS Key 162: Aromatic Ring`, `MF_Bit_1019: aromatic carbon c`, `CountFP2_Bit_356`):** Đóng góp dương lớn nhất ($\Delta \text{SHAP} = +0.105 \rightarrow +0.165\ \text{log units}$), phản ánh cơ chế **cộng gốc ái điện tử ($\text{HO}^\bullet$ addition)** cực nhanh vào đám mây electron $\pi$ của vòng thơm ($k_{\text{OH}} \sim 5 \times 10^9 - 10^{10}\ \text{M}^{-1}\text{s}^{-1}$).
   - **Liên kết đôi Alkene (`MACCS Key 99: C=C Double Bond`, $\Delta \text{SHAP} = +0.1465$):** Thúc đẩy cộng gốc trực tiếp vào liên kết bội $\text{C=C}$.
   - **Nguyên tử Lưu huỳnh hữu cơ (`MACCS Key 88: Sulfur Atom`, $\Delta \text{SHAP} = +0.0846$):** Thúc đẩy quá trình chuyển electron đơn (SET) và oxy hóa nguyên tử S giàu mật độ điện tử.
   - **Độ phức tạp liên hợp & Diện tích bề mặt tiếp xúc (`BertzCT`, `LabuteASA`, `Mean_pH`):** Tăng tiết diện va chạm phân tử và mật độ electron khi pH tăng (chuyển sang dạng khử proton phenolate/amine).
2. **Các đặc trưng kìm hãm tốc độ phản ứng ($\Delta \text{SHAP} < 0$, giảm $\log k_{\text{OH}}$, tăng hàng rào $\Delta G^\ddagger$):**
   - **Nhóm thế Halogen (`MACCS Key 134: Halogen F, Cl, Br, I`, $\Delta \text{SHAP} = -0.1436$):** Hiệu ứng cảm ứng hút điện tử mạnh ($-I$) làm nghèo mật độ điện tử trên khung cacbon, kìm hãm sự tấn công của gốc ái điện tử $\text{HO}^\bullet$.
   - **Điện tích dương riêng phần cực đại (`MaxPartialCharge`, $\Delta \text{SHAP} = -0.0197$) & Diện tích bề mặt phân cực cao (`TPSA`):** Phản ánh sự hiện diện của các nhóm hút điện tử mạnh ($-\text{NO}_2, -\text{COOH}, -\text{C=O}, -\text{CF}_3$) làm bất hoạt vòng thơm và nâng cao rào cản năng lượng hoạt hóa.

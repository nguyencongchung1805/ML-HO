# -*- coding: utf-8 -*-
"""
MASTER PIPELINE ORCHESTRATOR (GIAI ĐOẠN 2 -> GIAI ĐOẠN 6)
Đề tài: Ứng dụng học máy trong dự đoán động học phản ứng phân hủy các chất độc hại hữu cơ với gốc hydroxyl

Thực thi tuần tự toàn bộ quy trình nghiên cứu khép kín:
- Stage 2: Phân tích khám phá dữ liệu (EDA) & Trích xuất đặc trưng phân tử đa cấu hình (Morgan FP + 20 RDKit 2D Descriptors)
- Stage 3: Xây dựng, tối ưu hóa Optuna TPE & Thẩm định chéo 5-Fold cho 5 mô hình (DNN, XGBoost, RF, SVR, Hybrid Ensemble)
- Stage 4: Đánh giá Miền áp dụng (Applicability Domain - AD) theo chuẩn OECD (Williams Plot & Tanimoto Similarity)
- Stage 5: Giải thích mô hình & Phân tích cơ chế hóa học bằng Explainable AI (TreeSHAP, GradientSHAP & 2D Atomic Maps)
- Stage 6: Sàng lọc động học & Thời gian bán hủy AOPs cho 35 chất ô nhiễm hữu cơ mới nổi (CECs Case Study)
"""
import sys
import time

if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import stage2_eda_and_features
import stage3_model_training_optuna
import stage4_applicability_domain
import stage5_shap_mechanistic_xai
import stage6_cec_screening_and_pipeline


def main():
    t0 = time.time()
    print("#" * 85)
    print("BẮT ĐẦU CHẠY TOÀN BỘ PIPELINE NGHIÊN CỨU HỌC MÁY DỰ ĐOÁN ĐỘNG HỌC GỐC HYDROXYL (HO•)")
    print("#" * 85)

    stages = [
        ("STAGE 2: EDA & Feature Engineering", stage2_eda_and_features.main),
        ("STAGE 3: Model Training, Optuna Tuning & 5-Fold CV", stage3_model_training_optuna.main),
        ("STAGE 4: Applicability Domain (Williams Plot & Tanimoto)", stage4_applicability_domain.main),
        ("STAGE 5: Explainable AI (SHAP & 2D Reactive Sites)", stage5_shap_mechanistic_xai.main),
        ("STAGE 6: Emerging Contaminants (CECs) Screening", stage6_cec_screening_and_pipeline.main),
    ]

    for stage_name, func in stages:
        s_start = time.time()
        print(f"\n>>> ĐANG CHẠY {stage_name}...")
        func()
        print(f"<<< HOÀN TẤT {stage_name} ({time.time() - s_start:.1f}s)\n")

    print("#" * 85)
    print(f"🎉 TOÀN BỘ PIPELINE (STAGE 2 -> STAGE 6) HOÀN TẤT THÀNH CÔNG TRONG {time.time() - t0:.1f} GIÂY!")
    print("#" * 85)


if __name__ == "__main__":
    main()

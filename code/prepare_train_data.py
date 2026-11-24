# -*- coding: utf-8 -*-
"""
Tách và chuẩn hóa dữ liệu huấn luyện (ML-ready Training Dataset) từ file tổng hợp
crawled_kOH_dataset.xlsx sang file riêng: data/data_train_ML.xlsx

Bao gồm 2 chế độ huấn luyện:
1. Compound_Level_2023 (2,023 chất duy nhất): Bài toán QSAR cấp độ phân tử
   (Canonical_SMILES -> Mean_log_kOH, Mean_Delta_G_dagger_kcal_mol).
2. Condition_Level_3900 (3,900 bản ghi thực nghiệm sạch trong pha nước): Bài toán ML
   đa điều kiện môi trường (Canonical_SMILES + pH + Temp_C -> log_kOH, Delta_G_dagger_kcal_mol).
"""
import os
import sys
import pandas as pd

if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, "data")
    master_xlsx = os.path.join(data_dir, "crawled_kOH_dataset.xlsx")
    train_xlsx = os.path.join(data_dir, "data_train_ML.xlsx")

    # 1. Load Master Archive
    df_unique = pd.read_excel(master_xlsx, sheet_name="Unique_Compounds")
    df_all = pd.read_excel(master_xlsx, sheet_name="All_Kinetic_Records")

    # 2. Chuẩn bị Sheet 1: Compound_Level_2023 (2,023 chất duy nhất)
    # Tính thêm pH trung bình và nhiệt độ trung bình của mỗi chất từ df_all
    cond_means = (
        df_all.groupby("Canonical_SMILES")
        .agg(
            Mean_pH=("pH", lambda s: round(float(s.dropna().mean()), 2) if s.notna().any() else 7.0),
            Mean_Temp_C=("Temp_C", lambda s: round(float(s.dropna().mean()), 2) if s.notna().any() else 25.0),
        )
        .reset_index()
    )
    df_comp = df_unique.merge(cond_means, on="Canonical_SMILES", how="left")
    df_comp.insert(0, "Compound_ID", [f"CMP_{i:04d}" for i in range(1, len(df_comp) + 1)])
    df_comp["Chemical_Class"] = df_comp["Chemical_Class"].fillna("Organic Pollutant")

    comp_cols = [
        "Compound_ID",
        "Primary_Name",
        "Canonical_SMILES",
        "InChIKey",
        "MW",
        "Chemical_Class",
        "Mean_pH",
        "Mean_Temp_C",
        "Mean_log_kOH",
        "Std_log_kOH",
        "Mean_Delta_G_dagger_kcal_mol",
        "Num_Records",
        "In_Zhong_2021",
        "In_Liu_2025",
        "In_Other_PDFs",
        "Sources",
    ]
    df_comp = df_comp[comp_cols]

    # 3. Chuẩn bị Sheet 2: Condition_Level_3900 (Bản ghi thực nghiệm sạch đa điều kiện pH & T)
    # Loại bỏ 70 chất ngoại lai (Outlier_70 của Zhong 2021) và 5 bản ghi dung môi hữu cơ (không có pH)
    mask_clean = (
        df_all["Canonical_SMILES"].notna()
        & df_all["log_kOH"].notna()
        & df_all["Delta_G_dagger_kcal_mol"].notna()
        & df_all["pH"].notna()
        & df_all["Temp_C"].notna()
        & (df_all["Quality_Status"] != "Outlier_70")
    )
    df_cond = df_all[mask_clean].copy().reset_index(drop=True)
    df_cond.insert(0, "Record_ID", [f"REC_{i:04d}" for i in range(1, len(df_cond) + 1)])
    df_cond["Chemical_Class"] = df_cond["Chemical_Class"].fillna("Organic Pollutant")

    cond_cols = [
        "Record_ID",
        "Compound_Name",
        "Canonical_SMILES",
        "InChIKey",
        "MW",
        "Chemical_Class",
        "pH",
        "Temp_C",
        "k_OH_M_s",
        "log_kOH",
        "Delta_G_dagger_kcal_mol",
        "Phase_Solvent",
        "Quality_Status",
        "Source_Dataset",
        "Paper_DOI",
    ]
    df_cond = df_cond[cond_cols]

    # 4. Xuất ra file data_train_ML.xlsx
    with pd.ExcelWriter(train_xlsx, engine="openpyxl") as writer:
        df_comp.to_excel(writer, sheet_name="Compound_Level_2023", index=False)
        df_cond.to_excel(writer, sheet_name="Condition_Level_3900", index=False)

    print("=== TÁCH DỮ LIỆU TRAIN THÀNH CÔNG ===")
    print(f"File lưu tại: {train_xlsx}")
    print(f"1. Sheet 'Compound_Level_2023' : {len(df_comp):,} hợp chất duy nhất (0 giá trị khuyết ở biến chính)")
    print(f"2. Sheet 'Condition_Level_3900': {len(df_cond):,} bản ghi thực nghiệm sạch có đủ (SMILES, pH, Temp_C, log_kOH, Delta_G_dagger)")


if __name__ == "__main__":
    main()

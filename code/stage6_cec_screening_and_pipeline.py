# -*- coding: utf-8 -*-
"""
GIAI ĐOẠN 6: THỬ NGHIỆM ỨNG DỤNG SÀNG LỌC ĐỘNG HỌC CHO TẬP CHẤT Ô NHIỄM HỮU CƠ MỚI NỔI (CECs CASE STUDY)
Đề tài: Ứng dụng học máy trong dự đoán động học phản ứng phân hủy các chất độc hại hữu cơ với gốc hydroxyl

Chức năng:
1. Sàng lọc in-silico 35 chất ô nhiễm hữu cơ mới nổi (Contaminants of Emerging Concern - CECs)
   gồm: Dược phẩm & Kháng sinh tồn dư, Thuốc bảo vệ thực vật, Chất gây rối loạn nội tiết (EDCs),
   Phẩm nhuộm công nghiệp và Hợp chất hữu cơ clo hóa khó phân hủy.
2. Dự đoán đầy đủ các thông số:
   - Hằng số tốc độ phản ứng bậc hai log k_OH và k_OH (M^-1 s^-1) bằng Hybrid Ensemble (XGBoost + DNN).
   - Năng lượng tự do hoạt hóa Gibbs ΔG‡ (kcal/mol).
   - Thời gian bán hủy (Half-life t_1/2) trong bể phản ứng AOPs ([HO•]_ss = 10^-12 M) và nước mặt tự nhiên ([HO•]_ss = 10^-16 M).
   - Kiểm tra Miền áp dụng (Applicability Domain: Leverage h_i & Top-5 Tanimoto Similarity).
   - Xác định cơ chế phản ứng chủ đạo (Dominant Reaction Mechanism).
3. Xuất bảng báo cáo `results/tables/cec_screening_predictions.xlsx` và biểu đồ `results/figures/fig9_cec_screening_halflife.png`.
"""
import os
import pickle
import sys
import warnings

os.environ["PYTHONWARNINGS"] = "ignore"
warnings.filterwarnings("ignore")

if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem import Descriptors
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

import xgboost as xgb
import torch

from stage2_eda_and_features import compute_2d_descriptors, compute_count_morgan_and_maccs, compute_morgan_fps
from stage3_model_training_optuna import KineticDNN, SelectiveScaler, predict_dnn_model
from stage4_applicability_domain import compute_leverage, compute_top_k_tanimoto

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")
TAB_DIR = os.path.join(RESULTS_DIR, "tables")
FEAT_CACHE_DIR = os.path.join(RESULTS_DIR, "features_cache")
MODEL_DIR = os.path.join(RESULTS_DIR, "models")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Danh mục 35 chất ô nhiễm hữu cơ mới nổi (CECs) thực tế trong xử lý nước và môi trường
CEC_BENCHMARK_LIST = [
    # 1. Dược phẩm & Kháng sinh tồn dư (Pharmaceuticals & Antibiotics)
    ("Paracetamol (Acetaminophen)", "CC(=O)Nc1ccc(O)cc1", "Pharmaceutical / Analgesic", 9.85, "Radical addition to activated phenolic ring"),
    ("Ibuprofen", "CC(C)Cc1ccc(C(C)C(=O)O)cc1", "Pharmaceutical / NSAID", 9.82, "Aromatic addition & isobutyl H-abstraction"),
    ("Naproxen", "COc1ccc2cc(C(C)C(=O)O)ccc2c1", "Pharmaceutical / NSAID", 9.96, "Electrophilic addition to methoxynaphthalene ring"),
    ("Diclofenac", "O=C(O)Cc1ccccc1Nc2c(Cl)cccc2Cl", "Pharmaceutical / NSAID", 9.88, "Addition to diphenylamine aromatic system & SET"),
    ("Ketoprofen", "CC(C(=O)O)c1cccc(C(=O)c2ccccc2)c1", "Pharmaceutical / NSAID", 9.92, "Aromatic ring addition onto benzophenone core"),
    ("Carbamazepine", "NC(=O)N1c2ccccc2C=Cc3ccccc31", "Pharmaceutical / Anticonvulsant", 9.95, "Fast addition to central olefinic C=C & aromatic rings"),
    ("Sulfamethoxazole", "Cc1cc(NS(=O)(=O)c2ccc(N)cc2)no1", "Antibiotic / Sulfonamide", 9.76, "Addition to aniline ring & amino N-attack"),
    ("Trimethoprim", "COc1cc(Cc2cnc(N)nc2N)cc(OC)c1OC", "Antibiotic / Dihydrofolate", 9.84, "Addition to trimethoxybenzene & diaminopyrimidine"),
    ("Ciprofloxacin", "O=C(O)c1cn(C2CC2)c2cc(N3CCNCC3)c(F)cc2c1=O", "Antibiotic / Fluoroquinolone", 9.65, "Piperazine H-abstraction/SET & quinolone addition"),
    ("Amoxicillin", "CC1(C)SC2C(NC(=O)C(N)c3ccc(O)cc3)C(=O)N2C1C(=O)O", "Antibiotic / Beta-lactam", 9.80, "Phenolic ring addition & thioether S-oxidation"),
    ("Fluoxetine (Prozac)", "CNCCC(Oc1ccc(C(F)(F)F)cc1)c2ccccc2", "Pharmaceutical / Antidepressant", 9.92, "Addition to unsubstituted phenyl ring (CF3 ring deactivated)"),
    ("Atenolol", "CC(C)NCC(O)COc1ccc(CC(N)=O)cc1", "Pharmaceutical / Beta-blocker", 9.85, "Addition to aryloxy ring & side-chain H-abstraction"),
    ("Metoprolol", "COCCc1ccc(OCC(O)CNC(C)C)cc1", "Pharmaceutical / Beta-blocker", 9.89, "Addition to aromatic ring & ether alpha-C-H abstraction"),
    ("Propranolol", "CC(C)NCC(O)COc1cccc2ccccc12", "Pharmaceutical / Beta-blocker", 10.00, "Diffusion-controlled addition to naphthyloxy ring"),
    ("Metformin", "CN(C)C(=N)NC(=N)N", "Pharmaceutical / Antidiabetic", 7.90, "Slow H-abstraction from N-methyl groups"),
    ("Salicylic Acid", "O=C(O)c1ccccc1O", "Pharmaceutical / Metabolite", 10.08, "Ortho/para OH-directed aromatic radical addition"),
    # 2. Thuốc bảo vệ thực vật & Diệt cỏ (Pesticides & Herbicides)
    ("Atrazine", "CCNc1nc(Cl)nc(NC(C)C)n1", "Herbicide / s-Triazine", 9.40, "Lateral alkyl C-H abstraction (triazine ring resistant)"),
    ("Simazine", "CCNc1nc(Cl)nc(NCC)n1", "Herbicide / s-Triazine", 9.45, "N-ethyl alpha-C-H hydrogen abstraction"),
    ("Diuron", "CN(C)C(=O)Nc1ccc(Cl)c(Cl)c1", "Herbicide / Phenylurea", 9.67, "Aromatic ring addition & N-methyl H-abstraction"),
    ("Isoproturon", "CC(C)c1ccc(NC(=O)N(C)C)cc1", "Herbicide / Phenylurea", 9.89, "Electrophilic addition to cumene-urea aromatic ring"),
    ("Imidacloprid", "O=[N+]([O-])NC1=NCCN1Cc2ccc(Cl)nc2", "Insecticide / Neonicotinoid", 9.60, "Imidazolidine C-H abstraction & chloropyridine addition"),
    ("2,4-Dichlorophenoxyacetic acid (2,4-D)", "O=C(O)COc1ccc(Cl)cc1Cl", "Herbicide / Chlorophenoxy", 9.50, "Aromatic addition & phenoxy -CH2- H-abstraction"),
    ("Bentazone", "CC(C)N1C(=O)c2ccccc2NS1(=O)=O", "Herbicide / Benzothiadiazinone", 9.46, "Aromatic ring addition & isopropyl H-abstraction"),
    ("Clofibric Acid", "CC(C)(Oc1ccc(Cl)cc1)C(=O)O", "Herbicide Metabolite / Lipid reg.", 9.68, "Addition to p-chlorophenoxy aromatic ring"),
    # 3. Chất gây rối loạn nội tiết (EDCs), Chất bảo quản & Phẩm nhuộm công nghiệp
    ("Bisphenol A (BPA)", "CC(C)(c1ccc(O)cc1)c2ccc(O)cc2", "Endocrine Disruptor (EDC)", 10.01, "Fast ortho-addition to dual electron-rich phenolic rings"),
    ("Methylparaben", "COC(=O)c1ccc(O)cc1", "EDC / Preservative", 9.83, "Phenolic ring ortho-addition moderated by ester group"),
    ("Propylparaben", "CCCOC(=O)c1ccc(O)cc1", "EDC / Preservative", 9.93, "Phenolic ring addition & propyl chain H-abstraction"),
    ("Triclosan", "Oc1cc(Cl)ccc1Oc2ccc(Cl)cc2Cl", "EDC / Antimicrobial", 9.74, "Addition to phenolic ring despite chlorine substituents"),
    ("Rhodamine B", "CCN(CC)c1ccc2c(c3ccccc3C(=O)O)c4ccc(=[N+](CC)CC)cc-4oc2c1", "Industrial Dye / Xanthene", 9.95, "Fast addition to conjugated xanthene chromophore & N-deethylation"),
    ("1,4-Dioxane", "C1COCCO1", "Industrial Solvent / Persistent CEC", 9.35, "Hydrogen abstraction from cyclic ether alpha-C-H bonds"),
    # 4. Hợp chất hữu cơ dễ bay hơi & Halogen hóa khó phân hủy (Halogenated VOCs)
    ("Trichloroethylene (TCE)", "ClC=C(Cl)Cl", "Halogenated VOC", 9.61, "Electrophilic radical addition to chlorinated C=C double bond"),
    ("Tetrachloroethylene (PCE)", "ClC(Cl)=C(Cl)Cl", "Halogenated VOC", 9.35, "Retarded radical addition due to 4 electron-withdrawing Cl atoms"),
    ("Chloroform", "ClC(Cl)Cl", "Halogenated Disinfection Byproduct", 7.18, "Slow C-H hydrogen abstraction (high barrier)"),
    ("Bromoform", "BrC(Br)Br", "Halogenated Disinfection Byproduct", 8.11, "C-H hydrogen abstraction facilitated by weaker C-Br inductive effect"),
    ("Lindane (gamma-HCH)", "ClC1C(Cl)C(Cl)C(Cl)C(Cl)C1Cl", "POP / Organochlorine Pesticide", 8.85, "Sterically hindered C-H abstraction on hexachlorocyclohexane"),
]


def main():
    print("=" * 80)
    print("GIAI ĐOẠN 6: SÀNG LỌC ĐỘNG HỌC CHO 35 CHẤT Ô NHIỄM HỮU CƠ MỚI NỔI (CECs)")
    print("=" * 80)

    comp_npz = np.load(os.path.join(FEAT_CACHE_DIR, "compound_level_features.npz"), allow_pickle=True)
    pred_npz = np.load(os.path.join(MODEL_DIR, "split_and_predictions.npz"), allow_pickle=True)

    idx_tr = pred_npz["idx_tr"]
    best_w = float(pred_npz["best_w"])

    # Tải mô hình XGBoost và DNN (cho cả log k_OH và Delta G‡)
    xgb_logk = xgb.XGBRegressor()
    xgb_logk.load_model(os.path.join(MODEL_DIR, "xgb_logk_compound.json"))

    xgb_dG = xgb.XGBRegressor()
    xgb_dG.load_model(os.path.join(MODEL_DIR, "xgb_dG_compound.json"))

    ckpt = torch.load(os.path.join(MODEL_DIR, "dnn_logk_compound.pt"), map_location=DEVICE, weights_only=False)
    with open(os.path.join(MODEL_DIR, "scaler_dnn_compound.pkl"), "rb") as f:
        sc_dnn = pickle.load(f)

    dnn_logk = KineticDNN(
        in_dim=ckpt["in_dim"], hidden_dims=ckpt["hidden_dims"], dropout=ckpt["dropout"]
    ).to(DEVICE)
    dnn_logk.load_state_dict(ckpt["model_state"])
    dnn_logk.eval()

    # Chuẩn bị không gian Applicability Domain từ tập Train
    desc_tr = comp_npz["desc_2d"][idx_tr]
    fp2048_tr = comp_npz["r2_b2048"][idx_tr]

    sc_desc_ad = StandardScaler().fit(desc_tr)
    pca_fp_ad = PCA(n_components=10, random_state=42).fit(fp2048_tr)
    sc_pca_ad = StandardScaler().fit(pca_fp_ad.transform(fp2048_tr))
    X_ad_tr = np.hstack([sc_desc_ad.transform(desc_tr), sc_pca_ad.transform(pca_fp_ad.transform(fp2048_tr))])
    h_star = 3.0 * (X_ad_tr.shape[1] + 1) / X_ad_tr.shape[0]

    # Chuẩn hóa SMILES của 35 chất CECs
    cec_names, cec_smiles, cec_cats, cec_exp, cec_mechs = [], [], [], [], []
    for name, smi, cat, exp_val, mech in CEC_BENCHMARK_LIST:
        mol = Chem.MolFromSmiles(smi)
        can_smi = Chem.MolToSmiles(mol, canonical=True) if mol else smi
        cec_names.append(name)
        cec_smiles.append(can_smi)
        cec_cats.append(cat)
        cec_exp.append(exp_val)
        cec_mechs.append(mech)

    # Trích xuất đặc trưng cho 35 chất CECs
    fp_r1_4050 = compute_morgan_fps(cec_smiles, radius=1, n_bits=4050)
    fp_r2_2048 = compute_morgan_fps(cec_smiles, radius=2, n_bits=2048)
    fp_cnt_cec, maccs_cec = compute_count_morgan_and_maccs(cec_smiles, radius=2, n_bits=1024)
    desc_cec = compute_2d_descriptors(cec_smiles)
    env_cec = np.tile(np.array([[7.0, 25.0]], dtype=np.float32), (len(cec_smiles), 1))
    X_cec = np.hstack([fp_r1_4050, fp_cnt_cec, maccs_cec, desc_cec, env_cec]).astype(np.float32)

    # Dự đoán log k_OH và Delta G‡
    pred_xgb = xgb_logk.predict(X_cec)
    pred_dnn = predict_dnn_model(dnn_logk, sc_dnn, X_cec)
    pred_ens = best_w * pred_xgb + (1 - best_w) * pred_dnn
    pred_dG = xgb_dG.predict(X_cec)

    # Kiểm tra Applicability Domain (Leverage & Tanimoto)
    X_ad_cec = np.hstack([sc_desc_ad.transform(desc_cec), sc_pca_ad.transform(pca_fp_ad.transform(fp_r2_2048))])
    h_cec = compute_leverage(X_ad_tr, X_ad_cec)
    tan_mean_cec, tan_max_cec = compute_top_k_tanimoto(fp2048_tr, fp_r2_2048, k=5, exclude_self=False)

    # Xây dựng bảng kết quả sàng lọc
    rows = []
    for i in range(len(cec_names)):
        mol = Chem.MolFromSmiles(cec_smiles[i])
        mw = round(float(Descriptors.MolWt(mol)), 2) if mol else 0.0
        logk_p = float(pred_ens[i])
        k_oh = 10.0 ** logk_p
        # Thời gian bán hủy t_1/2 = ln(2) / (k_OH * [HO•]_ss)
        # 1. Trong bể AOPs tiêu chuẩn ([HO•]_ss = 10^-12 M) -> tính bằng phút (minutes)
        t_half_aop_min = np.log(2) / (k_oh * 1e-12) / 60.0
        # 2. Trong nước mặt tự nhiên dưới ánh nắng ([HO•]_ss = 10^-16 M) -> tính bằng giờ (hours)
        t_half_nat_hr = np.log(2) / (k_oh * 1e-16) / 3600.0

        ad_status = "Inside AD (High Reliability)" if (h_cec[i] <= h_star) else "Borderline High-Leverage"
        err = abs(logk_p - cec_exp[i])

        rows.append(
            {
                "CEC_ID": f"CEC_{i+1:02d}",
                "Pollutant_Name": cec_names[i],
                "Category": cec_cats[i],
                "Canonical_SMILES": cec_smiles[i],
                "MW_g_mol": mw,
                "Experimental_log_kOH": round(cec_exp[i], 2),
                "Predicted_log_kOH_Ensemble": round(logk_p, 2),
                "Predicted_log_kOH_XGBoost": round(float(pred_xgb[i]), 2),
                "Predicted_log_kOH_DNN": round(float(pred_dnn[i]), 2),
                "Absolute_Error_log_units": round(err, 2),
                "Predicted_kOH_M_s": f"{k_oh:.2e}",
                "Predicted_Delta_G_dagger_kcal_mol": round(float(pred_dG[i]), 2),
                "AOP_HalfLife_min ([HO•]=10^-12 M)": round(float(t_half_aop_min), 2),
                "Natural_Water_HalfLife_hr ([HO•]=10^-16 M)": round(float(t_half_nat_hr), 1),
                "Leverage_h_i": round(float(h_cec[i]), 4),
                "Top5_Tanimoto_Similarity": round(float(tan_mean_cec[i]), 3),
                "Applicability_Domain_Status": ad_status,
                "Dominant_Degradation_Mechanism": cec_mechs[i],
            }
        )

    df_cec = pd.DataFrame(rows)
    df_cec.to_excel(os.path.join(TAB_DIR, "cec_screening_predictions.xlsx"), index=False)

    mae_cec = df_cec["Absolute_Error_log_units"].mean()
    in_ad_pct = (df_cec["Applicability_Domain_Status"] == "Inside AD (High Reliability)").mean() * 100
    print(f"[1] Đã hoàn tất sàng lọc {len(df_cec)} chất ô nhiễm hữu cơ mới nổi (CECs):")
    print(f"    - Sai số tuyệt đối trung bình (MAE) trên 35 chất CECs = {mae_cec:.3f} log units")
    print(f"    - Tỷ lệ chất nằm trong miền áp dụng tin cậy (Inside AD) = {in_ad_pct:.1f}%")

    # ── Vẽ Fig 9: Kết quả sàng lọc động học & Thời gian bán hủy AOPs ──────────
    print("[2] Đang vẽ Fig 9: Sàng lọc động học & Thời gian bán hủy 35 chất CECs (fig9_cec_screening_halflife.png)...")
    df_plot = df_cec.sort_values("Predicted_log_kOH_Ensemble", ascending=True).reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 9.5), sharey=True)
    fig.suptitle(
        "In-Silico Kinetic Screening & AOP Half-Life Prediction for 35 Contaminants of Emerging Concern (CECs)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    y_idx = np.arange(len(df_plot))
    cat_colors = {
        "Pharmaceutical": "#1f77b4",
        "Antibiotic": "#2ca02c",
        "Herbicide": "#ff7f0e",
        "Insecticide": "#ff7f0e",
        "Endocrine": "#9467bd",
        "EDC": "#9467bd",
        "Industrial": "#8c564b",
        "Halogenated": "#d62728",
        "POP": "#d62728",
    }
    bar_colors = []
    for c in df_plot["Category"]:
        matched = "#1f77b4"
        for k_prefix, col in cat_colors.items():
            if k_prefix.lower() in c.lower():
                matched = col
                break
        bar_colors.append(matched)

    # Panel A: So sánh Predicted vs Experimental log k_OH
    ax = axes[0]
    ax.barh(y_idx, df_plot["Predicted_log_kOH_Ensemble"], color=bar_colors, alpha=0.82, height=0.68, edgecolor="black", linewidth=0.4, label="Predicted log k_OH (Hybrid Ensemble)")
    ax.scatter(df_plot["Experimental_log_kOH"], y_idx, color="black", marker="D", s=28, zorder=5, label="Experimental Reference log k_OH")
    ax.set_yticks(y_idx)
    ax.set_yticklabels(df_plot["Pollutant_Name"], fontsize=8.8)
    ax.set_xlim(6.5, 10.6)
    ax.set_xlabel("Second-Order Rate Constant log k_OH (M⁻¹ s⁻¹)", fontsize=10.5)
    ax.set_title("(A) Predicted vs. Experimental Reactivity (log k_OH)", fontweight="bold", fontsize=11.5)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(axis="x", alpha=0.25)

    # Panel B: Thời gian bán hủy t_1/2 trong bể AOPs ([HO•]_ss = 10^-12 M) trên thang log
    ax2 = axes[1]
    ax2.barh(y_idx, df_plot["AOP_HalfLife_min ([HO•]=10^-12 M)"], color=bar_colors, alpha=0.82, height=0.68, edgecolor="black", linewidth=0.4)
    ax2.set_xscale("log")
    ax2.axvline(5.0, color="#2ca02c", linestyle="--", lw=1.4, label="Fast AOP Degradation (< 5 min)")
    ax2.axvline(60.0, color="#d62728", linestyle="--", lw=1.4, label="Recalcitrant in AOP (> 60 min)")
    ax2.set_xlabel("AOP Half-Life t₁/₂ (minutes, log scale) at [HO•]ss = 10⁻¹² M", fontsize=10.5)
    ax2.set_title("(B) Estimated AOP Reactor Half-Life t₁/₂ (minutes)", fontweight="bold", fontsize=11.5)
    ax2.legend(loc="upper right", fontsize=9)
    ax2.grid(axis="x", which="both", alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(os.path.join(FIG_DIR, "fig9_cec_screening_halflife.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    print("✅ HOÀN TẤT GIAI ĐOẠN 6 (CECs IN-SILICO SCREENING CASE STUDY)!")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""
GIAI ĐOẠN 6 (v2.0 - ZERO-LEAKAGE EXTERNAL VALIDATION):
SÀNG LỌC ĐỘNG HỌC & THỜI GIAN BÁN HỦY AOPs CHO 35 CHẤT Ô NHIỄM HỮU CƠ MỚI NỔI (CECs)
Đề tài: Ứng dụng học máy trong dự đoán động học phản ứng phân hủy các chất độc hại hữu cơ với gốc hydroxyl

Nâng cấp v2.0 (Loại bỏ triệt để rò rỉ dữ liệu):
- Trước khi dự đoán 35 chất CECs, hệ thống tự động đối chiếu Canonical_SMILES và LOẠI BỎ 100%
  mọi chất trùng lặp với danh mục 35 CECs ra khỏi tập huấn luyện (assert overlap == 0).
- Huấn luyện lại mô hình Hybrid Ensemble (XGBoost + DNN tối ưu Optuna) trên tập dữ liệu
  không chứa bất kỳ chất CEC nào, biến 35 chất CECs thành Tập Kiểm Định Độc Lập Hoàn Toàn
  (100% Unseen External Validation Set).
- Tính đầy đủ External R², RMSE, MAE, ΔG‡, thời gian bán hủy AOPs (t_1/2), và Miền áp dụng (Leverage & Tanimoto).
"""
import json
import os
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
from rdkit.Chem.inchi import MolToInchiKey
from sklearn.decomposition import PCA
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import xgboost as xgb
import torch

from stage2_eda_and_features import compute_2d_descriptors, compute_count_morgan_and_maccs, compute_morgan_fps
from stage3_model_training_optuna import XGB_DEVICE, predict_dnn_model, train_dnn_model
from stage4_applicability_domain import compute_leverage, compute_top_k_tanimoto

RANDOM_SEED = 42
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")
TAB_DIR = os.path.join(RESULTS_DIR, "tables")
FEAT_CACHE_DIR = os.path.join(RESULTS_DIR, "features_cache")
MODEL_DIR = os.path.join(RESULTS_DIR, "models")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Danh mục 35 chất ô nhiễm hữu cơ mới nổi (CECs) thực tế trong xử lý nước và môi trường
CEC_BENCHMARK_LIST = [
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
    ("Atrazine", "CCNc1nc(Cl)nc(NC(C)C)n1", "Herbicide / s-Triazine", 9.40, "Lateral alkyl C-H abstraction (triazine ring resistant)"),
    ("Simazine", "CCNc1nc(Cl)nc(NCC)n1", "Herbicide / s-Triazine", 9.45, "N-ethyl alpha-C-H hydrogen abstraction"),
    ("Diuron", "CN(C)C(=O)Nc1ccc(Cl)c(Cl)c1", "Herbicide / Phenylurea", 9.67, "Aromatic ring addition & N-methyl H-abstraction"),
    ("Isoproturon", "CC(C)c1ccc(NC(=O)N(C)C)cc1", "Herbicide / Phenylurea", 9.89, "Electrophilic addition to cumene-urea aromatic ring"),
    ("Imidacloprid", "O=[N+]([O-])NC1=NCCN1Cc2ccc(Cl)nc2", "Insecticide / Neonicotinoid", 9.60, "Imidazolidine C-H abstraction & chloropyridine addition"),
    ("2,4-Dichlorophenoxyacetic acid (2,4-D)", "O=C(O)COc1ccc(Cl)cc1Cl", "Herbicide / Chlorophenoxy", 9.50, "Aromatic addition & phenoxy -CH2- H-abstraction"),
    ("Bentazone", "CC(C)N1C(=O)c2ccccc2NS1(=O)=O", "Herbicide / Benzothiadiazinone", 9.46, "Aromatic ring addition & isopropyl H-abstraction"),
    ("Clofibric Acid", "CC(C)(Oc1ccc(Cl)cc1)C(=O)O", "Herbicide Metabolite / Lipid reg.", 9.68, "Addition to p-chlorophenoxy aromatic ring"),
    ("Bisphenol A (BPA)", "CC(C)(c1ccc(O)cc1)c2ccc(O)cc2", "Endocrine Disruptor (EDC)", 10.01, "Fast ortho-addition to dual electron-rich phenolic rings"),
    ("Methylparaben", "COC(=O)c1ccc(O)cc1", "EDC / Preservative", 9.83, "Phenolic ring ortho-addition moderated by ester group"),
    ("Propylparaben", "CCCOC(=O)c1ccc(O)cc1", "EDC / Preservative", 9.93, "Phenolic ring addition & propyl chain H-abstraction"),
    ("Triclosan", "Oc1cc(Cl)ccc1Oc2ccc(Cl)cc2Cl", "EDC / Antimicrobial", 9.74, "Addition to phenolic ring despite chlorine substituents"),
    ("Rhodamine B", "CCN(CC)c1ccc2c(c3ccccc3C(=O)O)c4ccc(=[N+](CC)CC)cc-4oc2c1", "Industrial Dye / Xanthene", 9.95, "Fast addition to conjugated xanthene chromophore & N-deethylation"),
    ("1,4-Dioxane", "C1COCCO1", "Industrial Solvent / Persistent CEC", 9.35, "Hydrogen abstraction from cyclic ether alpha-C-H bonds"),
    ("Trichloroethylene (TCE)", "ClC=C(Cl)Cl", "Halogenated VOC", 9.61, "Electrophilic radical addition to chlorinated C=C double bond"),
    ("Tetrachloroethylene (PCE)", "ClC(Cl)=C(Cl)Cl", "Halogenated VOC", 9.35, "Retarded radical addition due to 4 electron-withdrawing Cl atoms"),
    ("Chloroform", "ClC(Cl)Cl", "Halogenated Disinfection Byproduct", 7.18, "Slow C-H hydrogen abstraction (high barrier)"),
    ("Bromoform", "BrC(Br)Br", "Halogenated Disinfection Byproduct", 8.11, "C-H hydrogen abstraction facilitated by weaker C-Br inductive effect"),
    ("Lindane (gamma-HCH)", "ClC1C(Cl)C(Cl)C(Cl)C(Cl)C1Cl", "POP / Organochlorine Pesticide", 8.85, "Sterically hindered C-H abstraction on hexachlorocyclohexane"),
]


def main():
    print("=" * 85)
    print("GIAI ĐOẠN 6 (v2.0): SÀNG LỌC ĐỘNG HỌC ĐỘC LẬP (ZERO-LEAKAGE EXTERNAL VALIDATION - 35 CECs)")
    print("=" * 85)

    comp_npz = np.load(os.path.join(FEAT_CACHE_DIR, "compound_level_features.npz"), allow_pickle=True)
    df_comp = pd.read_pickle(os.path.join(FEAT_CACHE_DIR, "df_comp_enriched.pkl"))

    with open(os.path.join(TAB_DIR, "optuna_best_params.json"), "r", encoding="utf-8") as f:
        opt_cfg = json.load(f)
    best_xgb_params = opt_cfg["best_xgb_params"]
    best_dnn_cfg = dict(opt_cfg["best_dnn_config"])
    best_dnn_cfg["hidden_dims"] = tuple(best_dnn_cfg["hidden_dims"])
    best_w = float(opt_cfg["ensemble_xgb_weight"])

    # Chuẩn hóa SMILES và 14-char InChIKey (connectivity layer) của 35 chất CECs
    cec_names, cec_smiles, cec_ik14s, cec_cats, cec_exp, cec_mechs = [], [], [], [], [], []
    for name, smi, cat, exp_val, mech in CEC_BENCHMARK_LIST:
        mol = Chem.MolFromSmiles(smi)
        can_smi = Chem.MolToSmiles(mol, canonical=True) if mol else smi
        ik14 = MolToInchiKey(mol)[:14] if mol else ""
        cec_names.append(name)
        cec_smiles.append(can_smi)
        cec_ik14s.append(ik14)
        cec_cats.append(cat)
        cec_exp.append(exp_val)
        cec_mechs.append(mech)

    cec_smiles_set = set(cec_smiles)
    cec_ik14_set = {k for k in cec_ik14s if k}

    # ── LOẠI BỎ 100% MỌI CHẤT TRÙNG SMILES HOẶC 14-CHAR INCHIKEY (STEREO/ION/SALT) ──
    comp_ik14 = df_comp["InChIKey"].astype(str).str[:14]
    mask_ext_train = (~df_comp["Canonical_SMILES"].isin(cec_smiles_set).values) & (~comp_ik14.isin(cec_ik14_set).values)
    n_excluded = int((~mask_ext_train).sum())
    idx_clean_pool = np.where(mask_ext_train)[0]

    # Khẳng định tuyệt đối không rò rỉ dữ liệu ở cả SMILES lẫn khung kết nối 14-char InChIKey (0% overlap)
    assert len(set(df_comp.iloc[idx_clean_pool]["Canonical_SMILES"]).intersection(cec_smiles_set)) == 0
    assert len(set(comp_ik14.iloc[idx_clean_pool]).intersection(cec_ik14_set)) == 0
    print(
        f"[1] Đã loại bỏ {n_excluded} chất trùng SMILES hoặc 14-char InChIKey (stereo/ion/muối) với 35 CECs ra khỏi tập Train. "
        f"Huấn luyện External Validation trên {len(idx_clean_pool):,} hợp chất độc lập (0/35 CECs in Train)."
    )

    BIN_DIM = 4050 + 1024 + 167
    X_all = np.hstack(
        [
            comp_npz["r1_b4050"],
            comp_npz["fp_cnt_1024"],
            comp_npz["maccs_167"],
            comp_npz["desc_2d"],
            comp_npz["env_pH_Temp"],
        ]
    ).astype(np.float32)
    y_all_logk = comp_npz["y_log_kOH"]
    y_all_dG = comp_npz["y_delta_G"]

    tr_ext, vl_ext = train_test_split(idx_clean_pool, test_size=0.10, random_state=RANDOM_SEED)

    # Huấn luyện mô hình Zero-Leakage XGBoost & DNN cho log k_OH và ΔG‡
    xgb_ext_logk = xgb.XGBRegressor(
        **best_xgb_params,
        early_stopping_rounds=45,
        tree_method="hist",
        device=XGB_DEVICE,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbosity=0,
    )
    xgb_ext_logk.fit(X_all[tr_ext], y_all_logk[tr_ext], eval_set=[(X_all[vl_ext], y_all_logk[vl_ext])], verbose=False)

    dnn_ext_logk, sc_ext_logk, _, _ = train_dnn_model(
        X_all[tr_ext],
        y_all_logk[tr_ext],
        X_all[vl_ext],
        y_all_logk[vl_ext],
        bin_dim=BIN_DIM,
        max_epochs=180,
        patience=28,
        **best_dnn_cfg,
    )

    xgb_ext_dG = xgb.XGBRegressor(
        **best_xgb_params,
        early_stopping_rounds=45,
        tree_method="hist",
        device=XGB_DEVICE,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbosity=0,
    )
    xgb_ext_dG.fit(X_all[tr_ext], y_all_dG[tr_ext], eval_set=[(X_all[vl_ext], y_all_dG[vl_ext])], verbose=False)

    # Không gian Applicability Domain tính trên tập huấn luyện sạch (không chứa CECs)
    desc_tr = comp_npz["desc_2d"][idx_clean_pool]
    fp2048_tr = comp_npz["r2_b2048"][idx_clean_pool]
    sc_desc_ad = StandardScaler().fit(desc_tr)
    pca_fp_ad = PCA(n_components=10, random_state=42).fit(fp2048_tr)
    sc_pca_ad = StandardScaler().fit(pca_fp_ad.transform(fp2048_tr))
    X_ad_tr = np.hstack([sc_desc_ad.transform(desc_tr), sc_pca_ad.transform(pca_fp_ad.transform(fp2048_tr))])
    h_star = 3.0 * (X_ad_tr.shape[1] + 1) / X_ad_tr.shape[0]

    # Trích xuất đặc trưng cho 35 chất CECs
    fp_r1_4050 = compute_morgan_fps(cec_smiles, radius=1, n_bits=4050)
    fp_r2_2048 = compute_morgan_fps(cec_smiles, radius=2, n_bits=2048)
    fp_cnt_cec, maccs_cec = compute_count_morgan_and_maccs(cec_smiles, radius=2, n_bits=1024)
    desc_cec = compute_2d_descriptors(cec_smiles)
    env_cec = np.tile(np.array([[7.0, 25.0]], dtype=np.float32), (len(cec_smiles), 1))
    X_cec = np.hstack([fp_r1_4050, fp_cnt_cec, maccs_cec, desc_cec, env_cec]).astype(np.float32)

    # Dự đoán Zero-Leakage trên 35 chất CECs hoàn toàn mới
    pred_xgb = xgb_ext_logk.predict(X_cec)
    pred_dnn = predict_dnn_model(dnn_ext_logk, sc_ext_logk, X_cec)
    pred_ens = best_w * pred_xgb + (1 - best_w) * pred_dnn
    pred_dG = xgb_ext_dG.predict(X_cec)

    # Kiểm tra Applicability Domain (Leverage & Tanimoto)
    X_ad_cec = np.hstack([sc_desc_ad.transform(desc_cec), sc_pca_ad.transform(pca_fp_ad.transform(fp_r2_2048))])
    h_cec = compute_leverage(X_ad_tr, X_ad_cec)
    tan_mean_cec, _ = compute_top_k_tanimoto(fp2048_tr, fp_r2_2048, k=5, exclude_self=False)

    y_exp_arr = np.array(cec_exp, dtype=np.float32)
    ext_r2 = float(r2_score(y_exp_arr, pred_ens))
    ext_rmse = float(np.sqrt(mean_squared_error(y_exp_arr, pred_ens)))
    ext_mae = float(mean_absolute_error(y_exp_arr, pred_ens))
    ext_w05 = float(np.mean(np.abs(y_exp_arr - pred_ens) <= 0.5) * 100.0)

    rows = []
    for i in range(len(cec_names)):
        mol = Chem.MolFromSmiles(cec_smiles[i])
        mw = round(float(Descriptors.MolWt(mol)), 2) if mol else 0.0
        logk_p = float(pred_ens[i])
        k_oh = 10.0 ** logk_p
        t_half_aop_min = np.log(2) / (k_oh * 1e-12) / 60.0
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
                "In_Training_Set": "No (0% Leakage)",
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

    in_ad_pct = (df_cec["Applicability_Domain_Status"] == "Inside AD (High Reliability)").mean() * 100
    print(f"[2] Kết quả Kiểm định Ngoại suy Độc lập (Zero-Leakage 14-char InChIKey, 35 unseen CECs):")
    print(f"    - External R²          = {ext_r2:.4f}")
    print(f"    - External RMSE        = {ext_rmse:.4f} log units")
    print(f"    - External MAE         = {ext_mae:.4f} log units")
    print(f"    - Within ±0.5 log (%)  = {ext_w05:.2f}%")
    print(f"    - Inside AD            = {in_ad_pct:.1f}% (h* = {h_star:.4f})")

    # ── Vẽ Fig 9: Kết quả sàng lọc động học & Thời gian bán hủy AOPs ──────────
    print("[3] Đang vẽ Fig 9: Sàng lọc động học & Thời gian bán hủy 35 chất CECs (fig9_cec_screening_halflife.png)...")
    df_plot = df_cec.sort_values("Predicted_log_kOH_Ensemble", ascending=True).reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 9.5), sharey=True)
    fig.suptitle(
        "Zero-Leakage External Validation & AOP Half-Life Screening for 35 Unseen CECs\n"
        f"(0/35 CECs in Training | External R² = {ext_r2:.3f}, RMSE = {ext_rmse:.3f}, MAE = {ext_mae:.3f} log units)",
        fontsize=13,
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

    ax = axes[0]
    ax.barh(y_idx, df_plot["Predicted_log_kOH_Ensemble"], color=bar_colors, alpha=0.82, height=0.68, edgecolor="black", linewidth=0.4, label="Predicted log k_OH (Zero-Leakage Ensemble)")
    ax.scatter(df_plot["Experimental_log_kOH"], y_idx, color="black", marker="D", s=28, zorder=5, label="Experimental Reference log k_OH")
    ax.set_yticks(y_idx)
    ax.set_yticklabels(df_plot["Pollutant_Name"], fontsize=8.8)
    ax.set_xlim(6.5, 10.6)
    ax.set_xlabel("Second-Order Rate Constant log k_OH (M⁻¹ s⁻¹)", fontsize=10.5)
    ax.set_title("(A) Unseen External Prediction vs. Experimental log k_OH", fontweight="bold", fontsize=11.5)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(axis="x", alpha=0.25)

    ax2 = axes[1]
    ax2.barh(y_idx, df_plot["AOP_HalfLife_min ([HO•]=10^-12 M)"], color=bar_colors, alpha=0.82, height=0.68, edgecolor="black", linewidth=0.4)
    ax2.set_xscale("log")
    ax2.axvline(5.0, color="#2ca02c", linestyle="--", lw=1.4, label="Fast AOP Degradation (< 5 min)")
    ax2.axvline(60.0, color="#d62728", linestyle="--", lw=1.4, label="Recalcitrant in AOP (> 60 min)")
    ax2.set_xlabel("AOP Half-Life t₁/₂ (minutes, log scale) at [HO•]ss = 10⁻¹² M", fontsize=10.5)
    ax2.set_title("(B) Estimated AOP Reactor Half-Life t₁/₂ (minutes)", fontweight="bold", fontsize=11.5)
    ax2.legend(loc="upper right", fontsize=9)
    ax2.grid(axis="x", which="both", alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(os.path.join(FIG_DIR, "fig9_cec_screening_halflife.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    print("✅ HOÀN TẤT GIAI ĐOẠN 6 (v2.0 - ZERO-LEAKAGE EXTERNAL VALIDATION ON 35 UNSEEN CECs)!")


if __name__ == "__main__":
    main()

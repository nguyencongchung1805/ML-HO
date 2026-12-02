# -*- coding: utf-8 -*-
"""
GIAI ĐOẠN 3B (v2.1 SUPPLEMENTARY SYNC):
ĐỒNG BỘ HOÀN THIỆN CÁC CHỈ TIÊU BỔ SUNG THEO ĐỀ CƯƠNG CHI TIẾT MỚI NHẤT (01/12/2026)

Chức năng (không ghi đè, giữ nguyên toàn vẹn kết quả v2.0 đã kiểm chứng):
1. Phân tích sai số dự đoán theo từng nhóm chức hóa học (12 Macro_Class) kèm ngưỡng |Δ log k_OH| <= 0.3 và <= 0.5 log units
   trên cả Full 5-Fold OOF (2,023 hợp chất) và Hold-Out Test (225 hợp chất).
   -> Xuất: results/tables/error_by_functional_class.xlsx & results/figures/fig14_error_by_functional_class.png
2. Khảo sát Pipeline chọn lọc đặc trưng chống rò rỉ dữ liệu (chỉ fit trên tập Train):
   - Lọc bit thưa (Bit Occupancy >= 1% trên tập Train)
   - Khử đa cộng tuyến chỉ số hóa lý 2D RDKit (loại cặp có |r| > 0.90)
   - Huấn luyện & đối chuẩn Compact Funnel MLP (512 -> 256 -> 128) và XGBoost trên tập đặc trưng đã lọc.
   -> Xuất: results/tables/filtered_features_and_compact_mlp.xlsx
3. Thẩm định GroupShuffleSplit theo 14-char InChIKey (0% trùng khung kết nối) cho tập đa điều kiện Condition_Level_3900.
   -> Xuất: results/tables/condition_inchikey_groupsplit.xlsx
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
import xgboost as xgb
import torch
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import GroupShuffleSplit

from stage2_eda_and_features import DESCRIPTOR_NAMES
from stage3_model_training_optuna import XGB_DEVICE, predict_dnn_model, train_dnn_model

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")
TAB_DIR = os.path.join(RESULTS_DIR, "tables")
FEAT_CACHE_DIR = os.path.join(RESULTS_DIR, "features_cache")
MODEL_DIR = os.path.join(RESULTS_DIR, "models")


def calc_ext_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    abs_err = np.abs(y_true - y_pred)
    return {
        "R2": round(float(r2_score(y_true, y_pred)), 4),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "Within_0.3_Pct": round(float(np.mean(abs_err <= 0.3) * 100.0), 2),
        "Within_0.5_Pct": round(float(np.mean(abs_err <= 0.5) * 100.0), 2),
    }


def analyze_errors_by_functional_class(df_comp, pred_npz):
    print("\n[1] Phân tích sai số dự đoán theo từng nhóm chức hóa học (Macro_Class, <=0.3 & <=0.5 log%)...")
    oof_preds = pred_npz["oof_preds"]
    y_all = pred_npz["y_all_logk"]
    idx_te = pred_npz["idx_te"]
    y_te = pred_npz["y_te"]
    p_ens_te = pred_npz["p_ens_te"]

    def _build_class_table(df_sub, yt, yp):
        tmp = df_sub[["Macro_Class"]].copy().reset_index(drop=True)
        tmp["y_true"] = yt
        tmp["y_pred"] = yp
        tmp["abs_err"] = np.abs(yt - yp)
        rows = []
        for cls, grp in tmp.groupby("Macro_Class"):
            if len(grp) == 0:
                continue
            err = grp["y_true"].values - grp["y_pred"].values
            ae = np.abs(err)
            rows.append(
                {
                    "Macro_Class": cls,
                    "Count": int(len(grp)),
                    "Mean_log_kOH": round(float(grp["y_true"].mean()), 3),
                    "RMSE": round(float(np.sqrt(np.mean(err ** 2))), 4),
                    "MAE": round(float(np.mean(ae)), 4),
                    "Within_0.3_Pct": round(float(np.mean(ae <= 0.3) * 100.0), 2),
                    "Within_0.5_Pct": round(float(np.mean(ae <= 0.5) * 100.0), 2),
                }
            )
        return pd.DataFrame(rows).sort_values("MAE", ascending=True).reset_index(drop=True)

    df_oof_cls = _build_class_table(df_comp, y_all, oof_preds)
    df_te_cls = _build_class_table(df_comp.iloc[idx_te], y_te, p_ens_te)

    # Tính tổng thể Within ±0.3 log% cho các tập chính
    m_te_ens = calc_ext_metrics(y_te, p_ens_te)
    m_te_xgb = calc_ext_metrics(y_te, pred_npz["p_xgb_te"])
    m_te_dnn = calc_ext_metrics(y_te, pred_npz["p_dnn_te"])
    m_oof = calc_ext_metrics(y_all, oof_preds)
    m_scaf = calc_ext_metrics(y_all[pred_npz["sc_te"]], pred_npz["ps_ens_te"])

    df_cec = pd.read_excel(os.path.join(TAB_DIR, "cec_screening_predictions.xlsx"))
    m_cec = calc_ext_metrics(df_cec["Experimental_log_kOH"], df_cec["Predicted_log_kOH_Ensemble"])

    df_overall_thresholds = pd.DataFrame(
        [
            {"Eval_Scenario": "Hold-Out Test (XGBoost Optuna)", **m_te_xgb},
            {"Eval_Scenario": "Hold-Out Test (DNN Optuna)", **m_te_dnn},
            {"Eval_Scenario": "Hold-Out Test (Hybrid Ensemble)", **m_te_ens},
            {"Eval_Scenario": "Full 5-Fold OOF CV (All 2,023 Compounds)", **m_oof},
            {"Eval_Scenario": "Bemis-Murcko Scaffold Split (0% Ring Overlap)", **m_scaf},
            {"Eval_Scenario": "35 Unseen CECs (Zero-Leakage 14-char InChIKey)", **m_cec},
        ]
    )

    with pd.ExcelWriter(os.path.join(TAB_DIR, "error_by_functional_class.xlsx"), engine="openpyxl") as writer:
        df_oof_cls.to_excel(writer, sheet_name="OOF_All_2023_By_Class", index=False)
        df_te_cls.to_excel(writer, sheet_name="HoldOut_Test_225_By_Class", index=False)
        df_overall_thresholds.to_excel(writer, sheet_name="Overall_Thresholds_0.3_0.5", index=False)

    print("    -> Overall ±0.3 & ±0.5 log% Summary:")
    print(df_overall_thresholds.to_string(index=False))

    # Vẽ Fig 14: Sai số theo nhóm chức hóa học (trên toàn bộ 2,023 hợp chất OOF để đủ mẫu mọi nhóm)
    df_plot = df_oof_cls[df_oof_cls["Count"] >= 20].sort_values("MAE", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(df_plot))

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.8), sharey=True)
    fig.suptitle(
        "Out-of-Fold Prediction Error Analysis Across 12 Chemical Functional Classes (Full 5-Fold CV, n = 2,023)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    ax = axes[0]
    bars = ax.barh(y_pos, df_plot["MAE"], color="#1f77b4", alpha=0.85, height=0.62, edgecolor="black", linewidth=0.5, label="MAE (log units)")
    ax.scatter(df_plot["RMSE"], y_pos, color="#d62728", marker="D", s=42, zorder=5, label="RMSE (log units)")
    for b, cnt in zip(bars, df_plot["Count"]):
        w = b.get_width()
        ax.text(w + 0.012, b.get_y() + b.get_height() / 2, f"{w:.3f} (n={int(cnt)})", va="center", fontsize=8.5, fontweight="bold")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_plot["Macro_Class"], fontsize=9.2)
    ax.set_xlim(0, max(df_plot["RMSE"].max() + 0.14, 0.72))
    ax.set_xlabel("Prediction Error (log units)")
    ax.set_title("(A) MAE & RMSE by Functional Class", fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(axis="x", alpha=0.25)

    ax2 = axes[1]
    h_b = 0.36
    ax2.barh(y_pos + h_b / 2, df_plot["Within_0.5_Pct"], height=h_b, color="#2ca02c", alpha=0.85, edgecolor="black", linewidth=0.4, label="Within ±0.5 log units (%)")
    ax2.barh(y_pos - h_b / 2, df_plot["Within_0.3_Pct"], height=h_b, color="#ff7f0e", alpha=0.85, edgecolor="black", linewidth=0.4, label="Within ±0.3 log units (%)")
    ax2.axvline(80.0, color="#2ca02c", linestyle="--", lw=1.2, alpha=0.7)
    ax2.set_xlim(0, 108)
    ax2.set_xlabel("Percentage of Predictions Within Error Band (%)")
    ax2.set_title("(B) Accuracy Within ±0.3 and ±0.5 log units", fontweight="bold")
    ax2.legend(loc="lower right", fontsize=9)
    ax2.grid(axis="x", alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(os.path.join(FIG_DIR, "fig14_error_by_functional_class.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("    -> Đã xuất bảng & hình: error_by_functional_class.xlsx & fig14_error_by_functional_class.png")


def run_filtered_features_and_compact_mlp(comp_npz, pred_npz, best_xgb_params):
    print("\n[2] Khảo sát Pipeline lọc độ thưa bit (occupancy >= 1%) & khử đa cộng tuyến (|r| > 0.90) + Compact Funnel MLP...")
    idx_tr = pred_npz["idx_tr"]
    idx_vl = pred_npz["idx_vl"]
    idx_te = pred_npz["idx_te"]
    y_logk = comp_npz["y_log_kOH"]

    # Gộp đặc trưng cấu trúc (4050 + 1024 + 167 = 5241) và biến liên tục (20 RDKit 2D + pH + Temp = 22)
    X_bin_all = np.hstack([comp_npz["r1_b4050"], comp_npz["fp_cnt_1024"], comp_npz["maccs_167"]]).astype(np.float32)
    X_desc_all = comp_npz["desc_2d"].astype(np.float32)
    X_env_all = comp_npz["env_pH_Temp"].astype(np.float32)

    # 1) Lọc bit thưa (chỉ fit trên tập Train để chống rò rỉ dữ liệu): giữ bit xuất hiện >= 1% số mẫu Train
    occ_rate_tr = (X_bin_all[idx_tr] > 0).mean(axis=0)
    keep_bin_mask = occ_rate_tr >= 0.01
    X_bin_filt = X_bin_all[:, keep_bin_mask]

    # 2) Khử đa cộng tuyến 2D RDKit Descriptors (chỉ fit trên tập Train): loại đặc trưng có |r| > 0.90
    corr_tr = pd.DataFrame(X_desc_all[idx_tr], columns=DESCRIPTOR_NAMES).corr().abs()
    upper = corr_tr.where(np.triu(np.ones(corr_tr.shape), k=1).astype(bool))
    dropped_desc = []
    keep_desc_idx = []
    for col_i, col_name in enumerate(DESCRIPTOR_NAMES):
        high_corr = upper[col_name][upper[col_name] > 0.90]
        if len(high_corr) > 0:
            dropped_desc.append(
                {
                    "Dropped_Descriptor": col_name,
                    "Correlated_With": ", ".join([f"{k} (r={v:.3f})" for k, v in high_corr.items()]),
                }
            )
        else:
            keep_desc_idx.append(col_i)

    X_cont_filt = np.hstack([X_desc_all[:, keep_desc_idx], X_env_all]).astype(np.float32)
    X_filt = np.hstack([X_bin_filt, X_cont_filt]).astype(np.float32)
    filt_bin_dim = X_bin_filt.shape[1]

    print(
        f"    -> Lọc đặc trưng (fit trên Train): Fingerprints {X_bin_all.shape[1]} -> {filt_bin_dim} bits (occ >= 1%) | "
        f"2D Descriptors {len(DESCRIPTOR_NAMES)} -> {len(keep_desc_idx)} (đã loại {len(dropped_desc)} biến |r|>0.90) | "
        f"Tổng chiều = {X_filt.shape[1]}"
    )

    # Huấn luyện Compact Funnel MLP (512 -> 256 -> 128, SiLU, Dropout 0.25) trên tập đặc trưng đã lọc
    mlp_compact, sc_mlp, _, _ = train_dnn_model(
        X_filt[idx_tr],
        y_logk[idx_tr],
        X_filt[idx_vl],
        y_logk[idx_vl],
        bin_dim=filt_bin_dim,
        hidden_dims=(512, 256, 128),
        dropout=0.25,
        act="silu",
        lr=8e-4,
        l1_rate=1e-5,
        l2_rate=2e-3,
        batch_size=96,
        max_epochs=180,
        patience=28,
        seed=RANDOM_SEED,
    )
    pm_tr = predict_dnn_model(mlp_compact, sc_mlp, X_filt[idx_tr])
    pm_vl = predict_dnn_model(mlp_compact, sc_mlp, X_filt[idx_vl])
    pm_te = predict_dnn_model(mlp_compact, sc_mlp, X_filt[idx_te])

    # Huấn luyện XGBoost trên tập đặc trưng đã lọc
    xgb_filt = xgb.XGBRegressor(
        **best_xgb_params,
        early_stopping_rounds=45,
        tree_method="hist",
        device=XGB_DEVICE,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbosity=0,
    )
    xgb_filt.fit(X_filt[idx_tr], y_logk[idx_tr], eval_set=[(X_filt[idx_vl], y_logk[idx_vl])], verbose=False)
    px_tr = xgb_filt.predict(X_filt[idx_tr])
    px_vl = xgb_filt.predict(X_filt[idx_vl])
    px_te = xgb_filt.predict(X_filt[idx_te])

    # Tổ hợp XGBoost (Filtered) + Compact Funnel MLP (Filtered)
    pe_tr = 0.65 * px_tr + 0.35 * pm_tr
    pe_vl = 0.65 * px_vl + 0.35 * pm_vl
    pe_te = 0.65 * px_te + 0.35 * pm_te

    rows = []
    for name, ptr, pvl, pte in [
        (f"Compact Funnel MLP (512-256-128, Filtered {X_filt.shape[1]}d)", pm_tr, pm_vl, pm_te),
        (f"XGBoost (Optuna, Filtered {X_filt.shape[1]}d)", px_tr, px_vl, px_te),
        (f"Ensemble (XGB + Compact MLP, Filtered {X_filt.shape[1]}d)", pe_tr, pe_vl, pe_te),
    ]:
        mtr = calc_ext_metrics(y_logk[idx_tr], ptr)
        mvl = calc_ext_metrics(y_logk[idx_vl], pvl)
        mte = calc_ext_metrics(y_logk[idx_te], pte)
        rows.append(
            {
                "Model": name,
                "Feature_Dim": X_filt.shape[1],
                "Train_R2": mtr["R2"],
                "Val_R2": mvl["R2"],
                "Val_RMSE": mvl["RMSE"],
                "Test_R2": mte["R2"],
                "Test_RMSE": mte["RMSE"],
                "Test_MAE": mte["MAE"],
                "Test_Within_0.3_Pct": mte["Within_0.3_Pct"],
                "Test_Within_0.5_Pct": mte["Within_0.5_Pct"],
            }
        )
        print(
            f"    - {name:<54} | Val R²={mvl['R2']:.4f} | Test R²={mte['R2']:.4f}, RMSE={mte['RMSE']:.4f}, "
            f"MAE={mte['MAE']:.4f}, ±0.3={mte['Within_0.3_Pct']:.1f}%, ±0.5={mte['Within_0.5_Pct']:.1f}%"
        )

    df_filt_res = pd.DataFrame(rows)
    df_dropped = pd.DataFrame(dropped_desc)
    with pd.ExcelWriter(os.path.join(TAB_DIR, "filtered_features_and_compact_mlp.xlsx"), engine="openpyxl") as writer:
        df_filt_res.to_excel(writer, sheet_name="Filtered_Models_Benchmark", index=False)
        df_dropped.to_excel(writer, sheet_name="Dropped_Collinear_Descriptors", index=False)


def run_condition_inchikey_groupsplit(cond_npz, df_cond):
    print("\n[3] Thẩm định Zero-Leakage GroupShuffleSplit theo 14-char InChIKey trên Condition_Level_3900...")
    X_cond = np.hstack([cond_npz["r1_b4050"], cond_npz["desc_2d"], cond_npz["env_pH_Temp"]]).astype(np.float32)
    y_cond = cond_npz["y_log_kOH"]
    ik14_groups = df_cond["InChIKey"].astype(str).str[:14].values

    gss_te = GroupShuffleSplit(n_splits=1, test_size=0.10, random_state=RANDOM_SEED)
    g_trval, g_te = next(gss_te.split(X_cond, y_cond, groups=ik14_groups))
    gss_vl = GroupShuffleSplit(n_splits=1, test_size=1.0 / 9.0, random_state=RANDOM_SEED)
    g_tr_rel, g_vl_rel = next(gss_vl.split(X_cond[g_trval], y_cond[g_trval], groups=ik14_groups[g_trval]))
    g_tr, g_vl = g_trval[g_tr_rel], g_trval[g_vl_rel]

    assert len(set(ik14_groups[g_tr]).intersection(set(ik14_groups[g_te]))) == 0, "14-char InChIKey leakage!"

    xgb_c = xgb.XGBRegressor(
        n_estimators=950,
        max_depth=8,
        learning_rate=0.045,
        subsample=0.82,
        colsample_bytree=0.45,
        min_child_weight=1.5,
        reg_alpha=0.25,
        reg_lambda=1.5,
        early_stopping_rounds=45,
        tree_method="hist",
        device=XGB_DEVICE,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbosity=0,
    )
    xgb_c.fit(X_cond[g_tr], y_cond[g_tr], eval_set=[(X_cond[g_vl], y_cond[g_vl])], verbose=False)

    dnn_c, sc_c, _, _ = train_dnn_model(
        X_cond[g_tr],
        y_cond[g_tr],
        X_cond[g_vl],
        y_cond[g_vl],
        bin_dim=4050,
        hidden_dims=(512, 256, 128),
        dropout=0.22,
        act="silu",
        lr=7e-4,
        batch_size=110,
        max_epochs=150,
        patience=24,
        seed=RANDOM_SEED,
    )
    p_tr = 0.65 * xgb_c.predict(X_cond[g_tr]) + 0.35 * predict_dnn_model(dnn_c, sc_c, X_cond[g_tr])
    p_vl = 0.65 * xgb_c.predict(X_cond[g_vl]) + 0.35 * predict_dnn_model(dnn_c, sc_c, X_cond[g_vl])
    p_te = 0.65 * xgb_c.predict(X_cond[g_te]) + 0.35 * predict_dnn_model(dnn_c, sc_c, X_cond[g_te])

    m_tr, m_vl, m_te = calc_ext_metrics(y_cond[g_tr], p_tr), calc_ext_metrics(y_cond[g_vl], p_vl), calc_ext_metrics(y_cond[g_te], p_te)
    print(
        f"    -> Condition_Level_3900 (14-char InChIKey GroupSplit, 0% overlap | Train={len(g_tr)}, Val={len(g_vl)}, Test={len(g_te)}):\n"
        f"       Train R²={m_tr['R2']:.4f} | Val R²={m_vl['R2']:.4f} | Test R²={m_te['R2']:.4f}, RMSE={m_te['RMSE']:.4f}, "
        f"MAE={m_te['MAE']:.4f}, ±0.3={m_te['Within_0.3_Pct']:.1f}%, ±0.5={m_te['Within_0.5_Pct']:.1f}%"
    )

    df_cond_ik = pd.DataFrame(
        [
            {"Split": "Train", "Records": len(g_tr), **m_tr},
            {"Split": "Validation", "Records": len(g_vl), **m_vl},
            {"Split": "Test (Unseen 14-char InChIKey)", "Records": len(g_te), **m_te},
        ]
    )
    df_cond_ik.to_excel(os.path.join(TAB_DIR, "condition_inchikey_groupsplit.xlsx"), index=False)


def main():
    print("=" * 85)
    print("GIAI ĐOẠN 3B (v2.1): ĐỒNG BỘ BỔ SUNG THEO ĐỀ CƯƠNG MỚI NHẤT (01/12/2026)")
    print("=" * 85)

    comp_npz = np.load(os.path.join(FEAT_CACHE_DIR, "compound_level_features.npz"), allow_pickle=True)
    cond_npz = np.load(os.path.join(FEAT_CACHE_DIR, "condition_level_features.npz"), allow_pickle=True)
    pred_npz = np.load(os.path.join(MODEL_DIR, "split_and_predictions.npz"), allow_pickle=True)
    df_comp = pd.read_pickle(os.path.join(FEAT_CACHE_DIR, "df_comp_enriched.pkl"))
    df_cond = pd.read_pickle(os.path.join(FEAT_CACHE_DIR, "df_cond_enriched.pkl"))

    with open(os.path.join(TAB_DIR, "optuna_best_params.json"), "r", encoding="utf-8") as f:
        best_xgb_params = json.load(f)["best_xgb_params"]

    analyze_errors_by_functional_class(df_comp, pred_npz)
    run_filtered_features_and_compact_mlp(comp_npz, pred_npz, best_xgb_params)
    run_condition_inchikey_groupsplit(cond_npz, df_cond)

    print("\n✅ HOÀN TẤT ĐỒNG BỘ BỔ SUNG v2.1!")


if __name__ == "__main__":
    main()

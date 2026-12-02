# -*- coding: utf-8 -*-
"""
GIAI ĐOẠN 4: ĐÁNH GIÁ MIỀN ÁP DỤNG (APPLICABILITY DOMAIN - AD) THEO TIÊU CHUẨN OECD
Đề tài: Ứng dụng học máy trong dự đoán động học phản ứng phân hủy các chất độc hại hữu cơ với gốc hydroxyl

Chức năng:
1. Thực thi Nguyên tắc số 3 của OECD đối với mô hình QSAR/QSPR:
   - Phương pháp 1: Ma trận đòn bẩy (Leverage Matrix, h_i) & Biểu đồ Williams Plot (Standardized Residuals vs. Leverage).
     Ngưỡng cảnh báo h* = 3*(p + 1) / n_train.
   - Phương pháp 2: Độ tương đồng cấu trúc Tanimoto (k-NN Tanimoto Similarity trên Morgan Fingerprints).
2. Xuất biểu đồ Williams Plot (`fig5_williams_plot_AD.png`) và Tanimoto AD (`fig6_tanimoto_AD_analysis.png`).
3. Xuất bảng thống kê độ bao phủ miền áp dụng (`applicability_domain_summary.xlsx`).
"""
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
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")
TAB_DIR = os.path.join(RESULTS_DIR, "tables")
FEAT_CACHE_DIR = os.path.join(RESULTS_DIR, "features_cache")
MODEL_DIR = os.path.join(RESULTS_DIR, "models")


def compute_leverage(X_train, X_query):
    """
    Tính đòn bẩy h_i = x_i^T (X_train^T X_train)^(-1) x_i
    với X đã bổ sung cột hệ số chắn (intercept = 1).
    """
    ones_tr = np.ones((X_train.shape[0], 1), dtype=np.float64)
    ones_qr = np.ones((X_query.shape[0], 1), dtype=np.float64)
    X_tr_aug = np.hstack([ones_tr, X_train.astype(np.float64)])
    X_qr_aug = np.hstack([ones_qr, X_query.astype(np.float64)])

    cov_inv = np.linalg.pinv(X_tr_aug.T @ X_tr_aug)
    # h_i = sum((X_qr_aug @ cov_inv) * X_qr_aug, axis=1)
    h = np.sum((X_qr_aug @ cov_inv) * X_qr_aug, axis=1)
    return h


def compute_top_k_tanimoto(fp_train, fp_query, k=5, exclude_self=False):
    """
    Tính trung bình độ tương đồng Tanimoto của k láng giềng gần nhất trong tập Train.
    Tanimoto(A, B) = (A . B) / (|A| + |B| - A . B)
    """
    A = fp_query.astype(np.float32)
    B = fp_train.astype(np.float32)
    dot = A @ B.T
    norm_a = A.sum(axis=1, keepdims=True)
    norm_b = B.sum(axis=1, keepdims=True).T
    denom = norm_a + norm_b - dot
    sim_mat = np.divide(dot, denom, out=np.zeros_like(dot), where=denom > 0)

    if exclude_self and A.shape[0] == B.shape[0]:
        np.fill_diagonal(sim_mat, -1.0)

    part = np.sort(sim_mat, axis=1)[:, -k:]
    return part.mean(axis=1), part[:, -1]  # (mean_top5_sim, max_top1_sim)


def main():
    print("=" * 80)
    print("GIAI ĐOẠN 4: ĐÁNH GIÁ MIỀN ÁP DỤNG (APPLICABILITY DOMAIN - OECD PRINCIPLE 3)")
    print("=" * 80)

    comp_npz = np.load(os.path.join(FEAT_CACHE_DIR, "compound_level_features.npz"), allow_pickle=True)
    pred_npz = np.load(os.path.join(MODEL_DIR, "split_and_predictions.npz"), allow_pickle=True)
    df_comp = pd.read_pickle(os.path.join(FEAT_CACHE_DIR, "df_comp_enriched.pkl"))

    idx_tr = pred_npz["idx_tr"]
    idx_vl = pred_npz["idx_vl"]
    idx_te = pred_npz["idx_te"]

    y_tr, y_vl, y_te = pred_npz["y_tr"], pred_npz["y_vl"], pred_npz["y_te"]
    p_tr, p_vl, p_te = pred_npz["p_ens_tr"], pred_npz["p_ens_vl"], pred_npz["p_ens_te"]

    # Chuẩn bị không gian đặc trưng cho ma trận đòn bẩy Leverage:
    # Kết hợp 20 chỉ số hóa lý 2D + 10 thành phần chính PCA từ Morgan Fingerprints (tổng p = 30 biến độc lập)
    desc_2d = comp_npz["desc_2d"]
    fp_2048 = comp_npz["r2_b2048"]

    sc_desc = StandardScaler()
    desc_tr_s = sc_desc.fit_transform(desc_2d[idx_tr])
    desc_vl_s = sc_desc.transform(desc_2d[idx_vl])
    desc_te_s = sc_desc.transform(desc_2d[idx_te])

    pca_fp = PCA(n_components=10, random_state=42)
    fp_tr_pca = pca_fp.fit_transform(fp_2048[idx_tr])
    fp_vl_pca = pca_fp.transform(fp_2048[idx_vl])
    fp_te_pca = pca_fp.transform(fp_2048[idx_te])

    sc_pca = StandardScaler()
    fp_tr_pca = sc_pca.fit_transform(fp_tr_pca)
    fp_vl_pca = sc_pca.transform(fp_vl_pca)
    fp_te_pca = sc_pca.transform(fp_te_pca)

    X_ad_tr = np.hstack([desc_tr_s, fp_tr_pca])
    X_ad_vl = np.hstack([desc_vl_s, fp_vl_pca])
    X_ad_te = np.hstack([desc_te_s, fp_te_pca])

    p_dim = X_ad_tr.shape[1]
    n_train = X_ad_tr.shape[0]
    h_star = 3.0 * (p_dim + 1) / n_train

    h_tr = compute_leverage(X_ad_tr, X_ad_tr)
    h_vl = compute_leverage(X_ad_tr, X_ad_vl)
    h_te = compute_leverage(X_ad_tr, X_ad_te)

    # Phần dư chuẩn hóa (Standardized Residuals) theo chuẩn OECD/Gramatica:
    # Sử dụng độ lệch chuẩn sai số Out-of-Fold 5-Fold CV (tránh dùng std trên Train bị overfit làm sai lệch ngưỡng ±3σ)
    res_tr = y_tr - p_tr
    res_vl = y_vl - p_vl
    res_te = y_te - p_te
    if "oof_std_res" in pred_npz:
        sigma_res = float(pred_npz["oof_std_res"])
        sigma_source = "5-Fold OOF CV"
    else:
        sigma_res = float(np.std(res_vl, ddof=1))
        sigma_source = "Validation Residuals"

    sr_tr = res_tr / sigma_res
    sr_vl = res_vl / sigma_res
    sr_te = res_te / sigma_res

    in_ad_tr = (h_tr <= h_star) & (np.abs(sr_tr) <= 3.0)
    in_ad_vl = (h_vl <= h_star) & (np.abs(sr_vl) <= 3.0)
    in_ad_te = (h_te <= h_star) & (np.abs(sr_te) <= 3.0)

    struct_in_tr = h_tr <= h_star
    struct_in_vl = h_vl <= h_star
    struct_in_te = h_te <= h_star

    print(f"[1] Ngưỡng đòn bẩy cảnh báo h* = 3(p+1)/n = {h_star:.4f} (p={p_dim}, n_train={n_train}) | σ_res ({sigma_source}) = {sigma_res:.4f}")
    print(
        f"    - Độ bao phủ cấu trúc (h <= h*): Train = {struct_in_tr.mean()*100:.2f}% | "
        f"Val = {struct_in_vl.mean()*100:.2f}% | Test = {struct_in_te.mean()*100:.2f}%"
    )
    print(
        f"    - Độ bao phủ toàn diện Williams AD (h <= h* & |SR| <= 3): "
        f"Train = {in_ad_tr.mean()*100:.2f}% | Val = {in_ad_vl.mean()*100:.2f}% | Test = {in_ad_te.mean()*100:.2f}%"
    )

    # ── Tính độ tương đồng Tanimoto trên Morgan Fingerprints ──────────────────
    print("[2] Đang tính toán độ tương đồng Tanimoto (Top-5 k-NN Similarity)...")
    tan_tr_mean, tan_tr_max = compute_top_k_tanimoto(fp_2048[idx_tr], fp_2048[idx_tr], k=5, exclude_self=True)
    tan_vl_mean, tan_vl_max = compute_top_k_tanimoto(fp_2048[idx_tr], fp_2048[idx_vl], k=5, exclude_self=False)
    tan_te_mean, tan_te_max = compute_top_k_tanimoto(fp_2048[idx_tr], fp_2048[idx_te], k=5, exclude_self=False)

    # Ngưỡng Tanimoto cảnh báo (5th percentile của tập Train)
    tanimoto_thresh = float(np.percentile(tan_tr_mean, 5))
    print(
        f"    - Ngưỡng Tanimoto Similarity (Top-5 Mean, 5th percentile) s* = {tanimoto_thresh:.3f} | "
        f"Tỷ lệ tập Test đạt s >= s*: {(tan_te_mean >= tanimoto_thresh).mean()*100:.2f}%"
    )

    # ── Vẽ Fig 5: Williams Plot ───────────────────────────────────────────────
    print("[3] Đang vẽ Fig 5: Biểu đồ Williams Plot (fig5_williams_plot_AD.png)...")
    fig, ax = plt.subplots(figsize=(10.5, 6.8))
    ax.axhspan(-3.0, 3.0, xmin=0, xmax=1, facecolor="#e8f5e9", alpha=0.35)

    ax.scatter(
        h_tr,
        sr_tr,
        alpha=0.35,
        s=22,
        color="#1f77b4",
        label=f"Training Set (n={len(h_tr)}, In-AD={in_ad_tr.mean()*100:.1f}%)",
    )
    ax.scatter(
        h_vl,
        sr_vl,
        alpha=0.70,
        s=32,
        color="#2ca02c",
        label=f"Validation Set (n={len(h_vl)}, In-AD={in_ad_vl.mean()*100:.1f}%)",
    )
    ax.scatter(
        h_te,
        sr_te,
        alpha=0.88,
        s=42,
        color="#d62728",
        edgecolors="black",
        linewidth=0.4,
        label=f"Hold-Out Test Set (n={len(h_te)}, In-AD={in_ad_te.mean()*100:.1f}%)",
    )

    ax.axhline(3.0, color="#d62728", linestyle="--", lw=1.4, label="Response Outlier Limit (±3σ)")
    ax.axhline(-3.0, color="#d62728", linestyle="--", lw=1.4)
    ax.axhline(0.0, color="#555555", linestyle="-", lw=0.8, alpha=0.6)
    ax.axvline(h_star, color="#ff7f0e", linestyle="-.", lw=1.8, label=f"Warning Leverage h* = {h_star:.4f}")

    max_h_plot = min(max(h_tr.max(), h_te.max()) * 1.05, h_star * 3.2)
    ax.set_xlim(0, max_h_plot)
    ax.set_ylim(-5.2, 5.2)

    ax.text(
        h_star * 0.45,
        4.3,
        "Applicability Domain (Reliable Zone)\n|SR| ≤ 3σ  &  h ≤ h*",
        fontsize=10,
        fontweight="bold",
        color="#1b5e20",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#2ca02c", alpha=0.9),
    )

    ax.set_title(
        "Williams Plot for Applicability Domain (AD) Assessment of the Hybrid Ensemble QSAR Model",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Leverage (h_i)", fontsize=11)
    ax.set_ylabel(f"Standardized Residuals (σ = {sigma_res:.3f} from {sigma_source})", fontsize=11)
    ax.legend(loc="lower right", fontsize=9.5, framealpha=0.92)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig5_williams_plot_AD.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ── Vẽ Fig 6: Tanimoto Similarity AD Analysis ─────────────────────────────
    print("[4] Đang vẽ Fig 6: Phân tích Tanimoto Similarity AD (fig6_tanimoto_AD_analysis.png)...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))
    fig.suptitle(
        "Structural Similarity Applicability Domain Based on Morgan Fingerprints (Tanimoto Metric)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )

    # Panel A: Phân bố độ tương đồng Tanimoto
    ax = axes[0]
    ax.hist(tan_tr_mean, bins=30, alpha=0.55, density=True, color="#1f77b4", label="Train Set (Top-5 k-NN)")
    ax.hist(tan_te_mean, bins=25, alpha=0.65, density=True, color="#d62728", label="Test Set (Top-5 k-NN)")
    ax.axvline(tanimoto_thresh, color="#ff7f0e", linestyle="--", lw=1.8, label=f"AD Threshold s* = {tanimoto_thresh:.3f}")
    ax.set_title("(A) Top-5 Nearest-Neighbor Tanimoto Similarity Distribution", fontweight="bold", fontsize=11)
    ax.set_xlabel("Mean Top-5 Tanimoto Similarity to Training Set")
    ax.set_ylabel("Density")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)

    # Panel B: Sai số tuyệt đối theo nhóm độ tương đồng Tanimoto
    ax = axes[1]
    all_tan = np.concatenate([tan_vl_mean, tan_te_mean])
    all_err = np.concatenate([np.abs(res_vl), np.abs(res_te)])
    bins_t = [0.0, 0.25, 0.40, 0.55, 1.01]
    labels_t = ["Low (<0.25)", "Moderate (0.25–0.40)", "High (0.40–0.55)", "Very High (>0.55)"]
    tan_cats = pd.cut(all_tan, bins=bins_t, labels=labels_t)
    df_tan_err = pd.DataFrame({"Similarity_Zone": tan_cats, "Abs_Error": all_err})

    zone_stats = (
        df_tan_err.groupby("Similarity_Zone", observed=False)["Abs_Error"]
        .agg(["count", "mean", "median"])
        .reset_index()
    )
    bars = ax.bar(
        zone_stats["Similarity_Zone"].astype(str),
        zone_stats["mean"],
        color=["#d62728", "#ff7f0e", "#2ca02c", "#1f77b4"],
        width=0.52,
        edgecolor="black",
        linewidth=0.6,
    )
    for b, cnt in zip(bars, zone_stats["count"]):
        h = b.get_height()
        ax.annotate(
            f"MAE={h:.2f}\n(n={cnt})",
            xy=(b.get_x() + b.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax.set_ylim(0, max(zone_stats["mean"]) * 1.28)
    ax.set_title("(B) Prediction Error (MAE) Across Tanimoto Similarity Zones", fontweight="bold", fontsize=11)
    ax.set_xlabel("Tanimoto Structural Similarity Zone")
    ax.set_ylabel("Mean Absolute Error (log units)")
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig6_tanimoto_AD_analysis.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Lưu bảng tổng hợp AD
    ad_summary = pd.DataFrame(
        [
            {
                "Split": "Training Set",
                "Total_Compounds": len(h_tr),
                "Warning_Leverage_h_star": round(h_star, 4),
                "Mean_Leverage_h": round(float(h_tr.mean()), 4),
                "Structural_AD_Coverage_Pct (h <= h*)": round(float(struct_in_tr.mean() * 100), 2),
                "Williams_AD_Coverage_Pct (h <= h* & |SR| <= 3)": round(float(in_ad_tr.mean() * 100), 2),
                "Response_Outliers_Count (|SR| > 3)": int((np.abs(sr_tr) > 3.0).sum()),
                "Mean_Top5_Tanimoto_Sim": round(float(tan_tr_mean.mean()), 3),
                "Tanimoto_AD_Coverage_Pct (s >= s*)": round(float((tan_tr_mean >= tanimoto_thresh).mean() * 100), 2),
            },
            {
                "Split": "Validation Set",
                "Total_Compounds": len(h_vl),
                "Warning_Leverage_h_star": round(h_star, 4),
                "Mean_Leverage_h": round(float(h_vl.mean()), 4),
                "Structural_AD_Coverage_Pct (h <= h*)": round(float(struct_in_vl.mean() * 100), 2),
                "Williams_AD_Coverage_Pct (h <= h* & |SR| <= 3)": round(float(in_ad_vl.mean() * 100), 2),
                "Response_Outliers_Count (|SR| > 3)": int((np.abs(sr_vl) > 3.0).sum()),
                "Mean_Top5_Tanimoto_Sim": round(float(tan_vl_mean.mean()), 3),
                "Tanimoto_AD_Coverage_Pct (s >= s*)": round(float((tan_vl_mean >= tanimoto_thresh).mean() * 100), 2),
            },
            {
                "Split": "Hold-Out Test Set",
                "Total_Compounds": len(h_te),
                "Warning_Leverage_h_star": round(h_star, 4),
                "Mean_Leverage_h": round(float(h_te.mean()), 4),
                "Structural_AD_Coverage_Pct (h <= h*)": round(float(struct_in_te.mean() * 100), 2),
                "Williams_AD_Coverage_Pct (h <= h* & |SR| <= 3)": round(float(in_ad_te.mean() * 100), 2),
                "Response_Outliers_Count (|SR| > 3)": int((np.abs(sr_te) > 3.0).sum()),
                "Mean_Top5_Tanimoto_Sim": round(float(tan_te_mean.mean()), 3),
                "Tanimoto_AD_Coverage_Pct (s >= s*)": round(float((tan_te_mean >= tanimoto_thresh).mean() * 100), 2),
            },
        ]
    )
    # Thống kê định lượng độ chính xác Trong AD vs. Ngoài AD trên Val + Test (và riêng Test)
    def _zone_metrics(name, y_t, y_p, mask_in):
        rows_z = []
        for lbl, m in [("Inside Structural AD (h <= h*)", mask_in), ("Outside Structural AD (h > h*)", ~mask_in)]:
            cnt = int(m.sum())
            if cnt == 0:
                rows_z.append({"Eval_Set": name, "AD_Zone": lbl, "Count": 0, "RMSE": np.nan, "MAE": np.nan, "Within_0.5_Pct": np.nan})
            else:
                err = y_t[m] - y_p[m]
                rows_z.append(
                    {
                        "Eval_Set": name,
                        "AD_Zone": lbl,
                        "Count": cnt,
                        "RMSE": round(float(np.sqrt(np.mean(err ** 2))), 4),
                        "MAE": round(float(np.mean(np.abs(err))), 4),
                        "Within_0.5_Pct": round(float(np.mean(np.abs(err) <= 0.5) * 100.0), 2),
                    }
                )
        return rows_z

    df_in_out_ad = pd.DataFrame(
        _zone_metrics("Hold-Out Test Set", y_te, p_te, struct_in_te)
        + _zone_metrics("Validation + Test Combined", np.concatenate([y_vl, y_te]), np.concatenate([p_vl, p_te]), np.concatenate([struct_in_vl, struct_in_te]))
    )

    with pd.ExcelWriter(os.path.join(TAB_DIR, "applicability_domain_summary.xlsx"), engine="openpyxl") as writer:
        ad_summary.to_excel(writer, sheet_name="AD_Coverage_Summary", index=False)
        df_in_out_ad.to_excel(writer, sheet_name="Inside_vs_Outside_AD", index=False)

    print("    - So sánh độ chính xác Inside vs. Outside Structural AD (h <= h*):")
    for _, rz in df_in_out_ad.iterrows():
        print(f"      * {rz['Eval_Set']} | {rz['AD_Zone']}: n={int(rz['Count'])}, RMSE={rz['RMSE']}, MAE={rz['MAE']}, ±0.5 log%={rz['Within_0.5_Pct']}")
    print("✅ HOÀN TẤT GIAI ĐOẠN 4 (APPLICABILITY DOMAIN - WILLIAMS PLOT OOF & TANIMOTO)!")


if __name__ == "__main__":
    main()

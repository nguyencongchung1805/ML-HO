# -*- coding: utf-8 -*-
"""
GIAI ĐOẠN 5: GIẢI THÍCH MÔ HÌNH & PHÂN TÍCH CƠ CHẾ HÓA HỌC BẰNG EXPLAINABLE AI (SHAP)
Đề tài: Ứng dụng học máy trong dự đoán động học phản ứng phân hủy các chất độc hại hữu cơ với gốc hydroxyl

Chức năng:
1. Tính toán giá trị SHAP cho cả mô hình cây (TreeSHAP trên XGBoost) và mạng nơ-ron sâu (GradientSHAP trên DNN).
2. Phân tích toàn cục (Global Interpretation):
   - Vẽ biểu đồ SHAP Beeswarm Plot & Mean |SHAP| Bar Plot (`fig7_shap_global_beeswarm_bar.png`).
3. Giải mã tự động các bit Morgan Fingerprint hàng đầu sang nhóm chức hóa học (RDKit Substructure Decoding)
   và đối chiếu với 3 cơ chế phản ứng của gốc HO• (Cộng gốc ái điện tử, Tách nguyên tử H, Chuyển electron / Kìm hãm do hút điện tử).
   - Xuất bảng cơ chế chi tiết: `results/tables/shap_top_features_mechanisms.xlsx`.
4. Phân tích cục bộ & Bản đồ nhiệt vị trí phản ứng 2D cấp độ nguyên tử (2D Atomic Reactive Site Attribution):
   - Ánh xạ giá trị SHAP của các bit fingerprint ngược lại từng nguyên tử trên phân tử và vẽ bản đồ cấu trúc 2D
     cho 8 chất ô nhiễm tiêu biểu (`fig8_shap_2d_reactive_sites.png`).
"""
import io
import os
import pickle
import re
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
from PIL import Image

from rdkit import Chem
from rdkit.Chem import AllChem, MACCSkeys
from rdkit.Chem.Draw import rdMolDraw2D

import xgboost as xgb
import torch
import shap

from stage2_eda_and_features import (
    DESCRIPTOR_NAMES,
    compute_2d_descriptors,
    compute_count_morgan_and_maccs,
    compute_morgan_fps,
)
from stage3_model_training_optuna import KineticDNN, SelectiveScaler

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")
TAB_DIR = os.path.join(RESULTS_DIR, "tables")
FEAT_CACHE_DIR = os.path.join(RESULTS_DIR, "features_cache")
MODEL_DIR = os.path.join(RESULTS_DIR, "models")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def decode_morgan_bit_substructure(bit_idx, smiles_series, radius=1, n_bits=4050):
    """
    Tìm các phân tử có bit_idx = 1 và trích xuất chuỗi SMILES của mảnh cấu trúc (substructure fragment)
    tương ứng với bit đó bằng RDKit bitInfo.
    """
    frag_counts = {}
    example_names = []
    for smi in smiles_series:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            continue
        bi = {}
        _ = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits, bitInfo=bi)
        if bit_idx in bi:
            for atom_idx, rad in bi[bit_idx]:
                if rad == 0:
                    frag_smi = mol.GetAtomWithIdx(atom_idx).GetSymbol()
                    if mol.GetAtomWithIdx(atom_idx).GetIsAromatic():
                        frag_smi = frag_smi.lower() + " (aromatic atom)"
                else:
                    env = Chem.FindAtomEnvironmentOfRadiusN(mol, rad, atom_idx)
                    amap = {}
                    submol = Chem.PathToSubmol(mol, env, atomMap=amap)
                    frag_smi = Chem.MolToSmiles(submol, canonical=True) if submol else "fragment"
                frag_counts[frag_smi] = frag_counts.get(frag_smi, 0) + 1
    if not frag_counts:
        return "Unoccupied / Rare Bit"
    top_frags = sorted(frag_counts.items(), key=lambda x: x[1], reverse=True)[:2]
    return " / ".join([f"{k}" for k, _ in top_frags])


MACCS_DESCRIPTIONS = {
    162: "Aromatic Ring Atom",
    165: "Cyclic Ring Structure",
    134: "Halogen Atom (F, Cl, Br, I)",
    98: "Heteroatom in 6-Membered Ring",
    99: "C=C Alkene Double Bond",
    88: "Sulfur Atom (S)",
    145: "6-Membered Ring System",
    125: "Aromatic Rings >= 2",
    107: "Halogen on Aliphatic/Aromatic Carbon",
    139: "Hydroxyl Group (-OH)",
    157: "C-O Single Bond (Alcohol/Ether/Ester)",
    160: "Methyl Group (-CH3)",
    161: "Nitrogen Atom (N)",
    163: "6-Membered Ring",
    164: "Oxygen Atom (O)",
}


def get_maccs_description(m_key: int) -> str:
    if m_key in MACCS_DESCRIPTIONS:
        return MACCS_DESCRIPTIONS[m_key]
    if m_key in MACCSkeys.smartsPatts:
        return f"SMARTS: {MACCSkeys.smartsPatts[m_key][0]}"
    return f"MACCS Key #{m_key}"


def infer_chemical_mechanism(feat_name, sub_desc, delta_shap):
    """Phân giải ý nghĩa cơ chế hóa học lượng tử của đặc trưng dựa trên cấu trúc và dấu SHAP."""
    direction = "Thúc đẩy phản ứng (Increases k_OH)" if delta_shap > 0 else "Kìm hãm phản ứng (Decreases k_OH)"
    fn_low = feat_name.lower()
    sub_low = sub_desc.lower()

    is_sulfur = (
        "sulfur" in sub_low
        or "(s)" in sub_low
        or bool(re.search(r"#16(?![0-9])", sub_low))
        or bool(re.search(r"(^|[\s/\[\(])s($|[\s/\]\)])", sub_low))
    )
    is_halogen_nitro = (
        "halogen" in sub_low
        or "[n+](=o)[o-]" in sub_low
        or "nitro" in sub_low
        or bool(re.search(r"(^|[\s,/\[\(])(cl|br|f|i)($|[\s,/\]\)])", sub_low))
    )

    if is_sulfur:
        mech = "Oxy hóa/chuyển electron nhanh tại nguyên tử Lưu huỳnh giàu điện tử (Sulfur Oxidation / SET)"
    elif is_halogen_nitro:
        mech = "Nhóm hút điện tử mạnh (-I/-M: Halogen, -NO2) làm giảm mật độ electron, cản trở gốc ái điện tử HO• tấn công"
    elif any(k in sub_low for k in ["c=c", "alkene", "double bond"]):
        mech = "Cộng gốc ái điện tử trực tiếp vào liên kết đôi C=C giàu electron π (Radical Addition to Alkene)"
    elif any(k in sub_low for k in ["aromatic", "ring", "cyclic"]):
        if delta_shap > 0:
            mech = "Cộng gốc ái điện tử vào vòng thơm/hệ liên hợp π (Electrophilic Radical Addition to Aromatic Ring)"
        else:
            mech = "Vòng dị vòng nghèo điện tử hoặc cản trở không gian làm giảm tốc độ cộng gốc HO•"
    elif "partialcharge" in fn_low:
        mech = "Phân bố điện tích riêng phần Gasteiger: Điện tích dương cực đại cao phản ánh tâm nghèo điện tử, kìm hãm gốc ái điện tử HO•"
    elif "mean_ph" in fn_low:
        mech = "Hiệu ứng pH dung dịch: pH cao chuyển dịch cân bằng sang dạng khử proton (phenolate/amine tự do) giàu mật độ electron hơn"
    elif any(k in fn_low for k in ["bertzct", "labuteasa", "mw", "molmr", "heavyatom", "valence", "hallkieralpha"]):
        if delta_shap > 0:
            mech = "Độ phức tạp liên hợp & diện tích bề mặt tiếp xúc (LabuteASA/BertzCT) lớn làm tăng tiết diện va chạm và số vị trí phản ứng"
        else:
            mech = "Hiệu ứng lai hóa & cản trở cấu trúc (HallKierAlpha) điều chỉnh rào cản năng lượng hoạt hóa ΔG‡"
    elif "tpsa" in fn_low:
        mech = "Diện tích bề mặt phân cực (TPSA): Nhiều nhóm chức phân cực hút điện tử (-COOH, -NO2, -C=O) làm bền hóa phân tử trước HO•"
    else:
        if delta_shap > 0:
            mech = "Tách nguyên tử Hydro (H-abstraction) từ liên kết C-H yếu hoặc cộng gốc vào tâm giàu mật độ electron"
        else:
            mech = "Cấu trúc liên kết C-H bền vững (BDE cao) hoặc hiệu ứng cảm ứng hút điện tử làm tăng hàng rào ΔG‡"
    return f"{direction} — {mech}"


def render_molecule_shap_2d(smiles, title_text, xgb_explainer, base_desc_func, radius=1, n_bits=4050):
    """
    Tính đóng góp SHAP của từng bit Morgan Fingerprint cho một phân tử cụ thể,
    phân bổ giá trị SHAP của các bit đang bật (bit=1) về các nguyên tử thành phần,
    và vẽ bản đồ nhiệt cấu trúc 2D bằng RDKit MolDraw2DCairo.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    fp_arr = compute_morgan_fps([smiles], radius=radius, n_bits=n_bits)
    fp_cnt_arr, maccs_arr = compute_count_morgan_and_maccs([smiles], radius=2, n_bits=1024)
    desc_arr = compute_2d_descriptors([smiles])
    env_arr = np.array([[7.0, 25.0]], dtype=np.float32)
    x_vec = np.hstack([fp_arr, fp_cnt_arr, maccs_arr, desc_arr, env_arr]).astype(np.float32)

    shap_vals = xgb_explainer.shap_values(x_vec)[0]
    fp_shap = shap_vals[:n_bits]
    cnt_shap = shap_vals[n_bits : n_bits + 1024]

    bi = {}
    _ = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits, bitInfo=bi)

    atom_weights = np.zeros(mol.GetNumAtoms(), dtype=np.float64)
    for bit_idx, info_list in bi.items():
        val = float(fp_shap[bit_idx])
        # Chia đều đóng góp của bit cho các nguyên tử nằm trong bán kính của bit đó
        atoms_involved = set()
        for center_atom, rad in info_list:
            atoms_involved.add(center_atom)
            if rad > 0:
                env = Chem.FindAtomEnvironmentOfRadiusN(mol, rad, center_atom)
                for b_idx in env:
                    bond = mol.GetBondWithIdx(b_idx)
                    atoms_involved.add(bond.GetBeginAtomIdx())
                    atoms_involved.add(bond.GetEndAtomIdx())
        if atoms_involved:
            share = val / len(atoms_involved)
            for a_idx in atoms_involved:
                atom_weights[a_idx] += share

    # Chuẩn hóa màu cho từng nguyên tử: Đỏ/Cam = Thúc đẩy phản ứng (SHAP > 0), Xanh dương = Kìm hãm (SHAP < 0)
    max_abs = max(np.max(np.abs(atom_weights)), 1e-4)
    norm_w = atom_weights / max_abs

    highlight_atoms = []
    highlight_colors = {}
    highlight_radii = {}
    for a_idx, w in enumerate(norm_w):
        if abs(w) > 0.08:
            highlight_atoms.append(a_idx)
            inten = min(0.85, 0.25 + 0.65 * abs(w))
            if w > 0:
                # Màu đỏ hồng (Reactive / Activating site)
                highlight_colors[a_idx] = (1.0, 1.0 - 0.65 * inten, 1.0 - 0.65 * inten)
            else:
                # Màu xanh lam (Deactivating site)
                highlight_colors[a_idx] = (1.0 - 0.65 * inten, 1.0 - 0.45 * inten, 1.0)
            highlight_radii[a_idx] = 0.38 + 0.15 * abs(w)

    AllChem.Compute2DCoords(mol)
    drawer = rdMolDraw2D.MolDraw2DCairo(460, 380)
    opts = drawer.drawOptions()
    opts.legendFontSize = 16
    opts.padding = 0.12
    drawer.DrawMolecule(
        mol,
        highlightAtoms=highlight_atoms,
        highlightAtomColors=highlight_colors,
        highlightAtomRadii=highlight_radii,
        highlightBonds=[],
        legend=title_text,
    )
    drawer.FinishDrawing()
    png_bytes = drawer.GetDrawingText()
    return Image.open(io.BytesIO(png_bytes))


def main():
    print("=" * 80)
    print("GIAI ĐOẠN 5: GIẢI THÍCH MÔ HÌNH & CƠ CHẾ HÓA HỌC BẰNG EXPLAINABLE AI (SHAP)")
    print("=" * 80)

    comp_npz = np.load(os.path.join(FEAT_CACHE_DIR, "compound_level_features.npz"), allow_pickle=True)
    pred_npz = np.load(os.path.join(MODEL_DIR, "split_and_predictions.npz"), allow_pickle=True)
    df_comp = pd.read_pickle(os.path.join(FEAT_CACHE_DIR, "df_comp_enriched.pkl"))

    X_hybrid = np.hstack(
        [comp_npz["r1_b4050"], comp_npz["fp_cnt_1024"], comp_npz["maccs_167"], comp_npz["desc_2d"], comp_npz["env_pH_Temp"]]
    ).astype(np.float32)
    n_bits = 4050
    feature_names = (
        [f"MF_Bit_{i}" for i in range(n_bits)]
        + [f"CountFP2_Bit_{i}" for i in range(1024)]
        + [f"MACCS_Key_{i}" for i in range(167)]
        + list(DESCRIPTOR_NAMES)
        + ["Mean_pH", "Mean_Temp_C"]
    )

    idx_tr = pred_npz["idx_tr"]
    idx_te = pred_npz["idx_te"]

    # Tải mô hình XGBoost và DNN đã huấn luyện
    xgb_model = xgb.XGBRegressor()
    xgb_model.load_model(os.path.join(MODEL_DIR, "xgb_logk_compound.json"))

    print("[1] Đang tính toán TreeSHAP trên toàn bộ 2,023 hợp chất cho mô hình XGBoost...")
    explainer_xgb = shap.TreeExplainer(xgb_model)
    shap_values_xgb = explainer_xgb.shap_values(X_hybrid)

    print("[2] Đang tính toán GradientSHAP cho mô hình Deep Neural Network (DNN)...")
    ckpt = torch.load(os.path.join(MODEL_DIR, "dnn_logk_compound.pt"), map_location=DEVICE, weights_only=False)
    with open(os.path.join(MODEL_DIR, "scaler_dnn_compound.pkl"), "rb") as f:
        sc_dnn = pickle.load(f)

    dnn_model = KineticDNN(
        in_dim=ckpt["in_dim"],
        hidden_dims=tuple(ckpt["hidden_dims"]),
        dropout=ckpt["dropout"],
        act=ckpt.get("act", "relu"),
    ).to(DEVICE)
    dnn_model.load_state_dict(ckpt["model_state"])
    dnn_model.eval()

    # Wrapper có chiều đầu ra (batch, 1) cho GradientExplainer của SHAP
    class DNNWrapper(torch.nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base

        def forward(self, x):
            return self.base(x).unsqueeze(-1)

    X_tr_scaled = torch.FloatTensor(sc_dnn.transform(X_hybrid[idx_tr[:250]])).to(DEVICE)
    X_te_scaled = torch.FloatTensor(sc_dnn.transform(X_hybrid[idx_te])).to(DEVICE)
    grad_explainer = shap.GradientExplainer(DNNWrapper(dnn_model), X_tr_scaled)
    shap_values_dnn_te = grad_explainer.shap_values(X_te_scaled)
    if isinstance(shap_values_dnn_te, list):
        shap_values_dnn_te = shap_values_dnn_te[0]
    if shap_values_dnn_te.ndim == 3:
        shap_values_dnn_te = shap_values_dnn_te.squeeze(-1)

    # ── BƯỚC 3: GIẢI MÃ TOP 25 ĐẶC TRƯNG QUAN TRỌNG NHẤT & CƠ CHẾ HÓA HỌC ──
    print("[3] Đang giải mã cấu trúc hóa học của Top 25 đặc trưng SHAP quan trọng nhất...")
    mean_abs_shap = np.abs(shap_values_xgb).mean(axis=0)
    top25_idx = np.argsort(mean_abs_shap)[::-1][:25]

    mech_rows = []
    pretty_feature_names = list(feature_names)

    for rank, f_idx in enumerate(top25_idx, start=1):
        fname = feature_names[f_idx]
        f_col = X_hybrid[:, f_idx]
        s_col = shap_values_xgb[:, f_idx]

        if f_idx < n_bits:
            sub_str = decode_morgan_bit_substructure(
                f_idx, df_comp["Canonical_SMILES"], radius=1, n_bits=n_bits
            )
            mask_on = f_col > 0.5
            mean_shap_on = float(s_col[mask_on].mean()) if mask_on.any() else 0.0
            mean_shap_off = float(s_col[~mask_on].mean()) if (~mask_on).any() else 0.0
            delta_shap = mean_shap_on - mean_shap_off
            short_sub = sub_str.split(" / ")[0][:22]
            pretty_feature_names[f_idx] = f"Bit {f_idx} [{short_sub}]"
            ftype = "Morgan Fingerprint Bit (r=1)"
            freq_pct = round(float(mask_on.mean() * 100), 1)
        elif f_idx < n_bits + 1024:
            c_bit = f_idx - n_bits
            sub_str = decode_morgan_bit_substructure(
                c_bit, df_comp["Canonical_SMILES"], radius=2, n_bits=1024
            )
            mask_on = f_col > 0.05
            mean_shap_on = float(s_col[mask_on].mean()) if mask_on.any() else 0.0
            mean_shap_off = float(s_col[~mask_on].mean()) if (~mask_on).any() else 0.0
            delta_shap = mean_shap_on - mean_shap_off
            short_sub = sub_str.split(" / ")[0][:22]
            pretty_feature_names[f_idx] = f"CntBit {c_bit} [{short_sub}]"
            ftype = "Count Morgan FP (r=2)"
            freq_pct = round(float(mask_on.mean() * 100), 1)
        elif f_idx < n_bits + 1024 + 167:
            m_key = f_idx - (n_bits + 1024)
            maccs_desc = get_maccs_description(m_key)
            sub_str = f"MACCS #{m_key}: {maccs_desc}"
            mask_on = f_col > 0.5
            mean_shap_on = float(s_col[mask_on].mean()) if mask_on.any() else 0.0
            mean_shap_off = float(s_col[~mask_on].mean()) if (~mask_on).any() else 0.0
            delta_shap = mean_shap_on - mean_shap_off
            pretty_feature_names[f_idx] = f"MACCS {m_key} [{maccs_desc[:22]}]"
            ftype = "MACCS Structural Key"
            freq_pct = round(float(mask_on.mean() * 100), 1)
        else:
            sub_str = f"Physicochemical / Condition ({fname})"
            corr_val = np.corrcoef(f_col, s_col)[0, 1]
            delta_shap = float(corr_val * mean_abs_shap[f_idx])
            pretty_feature_names[f_idx] = f"Desc: {fname}"
            ftype = "RDKit 2D / Condition"
            freq_pct = 100.0

        mech_text = infer_chemical_mechanism(fname, sub_str, delta_shap)
        mech_rows.append(
            {
                "Rank": rank,
                "Feature_Name": fname,
                "Display_Label": pretty_feature_names[f_idx],
                "Feature_Type": ftype,
                "Decoded_Chemical_Substructure": sub_str,
                "Occurrence_Pct": freq_pct,
                "Mean_Abs_SHAP": round(float(mean_abs_shap[f_idx]), 4),
                "Directional_Effect_SHAP": round(float(delta_shap), 4),
                "Chemical_Reaction_Mechanism": mech_text,
            }
        )

    df_mech = pd.DataFrame(mech_rows)
    df_mech.to_excel(os.path.join(TAB_DIR, "shap_top_features_mechanisms.xlsx"), index=False)
    print("  -> Đã xuất bảng giải mã cơ chế hóa học: results/tables/shap_top_features_mechanisms.xlsx")

    # ── BƯỚC 4: VẼ BIỂU ĐỒ GLOBAL SHAP (Beeswarm & Bar Plot - Fig 7) ─────────
    print("[4] Đang vẽ Fig 7: Biểu đồ Global SHAP Beeswarm & Bar Plot (fig7_shap_global_beeswarm_bar.png)...")
    top20_idx = top25_idx[:20]
    top20_names = [pretty_feature_names[i] for i in top20_idx]

    fig = plt.figure(figsize=(16, 7.8))
    fig.suptitle(
        "Global Explainable AI (SHAP) Analysis of Molecular Substructures & Physicochemical Descriptors",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Mean |SHAP| Bar Plot có phân màu Thúc đẩy (Đỏ) vs Kìm hãm (Xanh)
    ax1 = fig.add_subplot(1, 2, 1)
    y_pos = np.arange(len(top20_idx))[::-1]
    vals_bar = mean_abs_shap[top20_idx]
    dirs_bar = [df_mech.loc[i, "Directional_Effect_SHAP"] for i in range(20)]
    colors_bar = ["#d62728" if d > 0 else "#1f77b4" for d in dirs_bar]

    ax1.barh(y_pos, vals_bar, color=colors_bar, edgecolor="black", linewidth=0.5, height=0.68)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(top20_names, fontsize=9)
    ax1.set_xlabel("Mean |SHAP Value| (Impact on log k_OH in log units)", fontsize=10.5)
    ax1.set_title("(A) Top-20 Feature Importance & Directional Role", fontweight="bold", fontsize=11.5)
    ax1.grid(axis="x", alpha=0.25)

    # Chú giải màu sắc cơ chế
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#d62728", edgecolor="black", label="Activating Feature (Promotes HO• attack, ΔSHAP > 0)"),
        Patch(facecolor="#1f77b4", edgecolor="black", label="Deactivating Feature (Inhibits HO• attack, ΔSHAP < 0)"),
    ]
    ax1.legend(handles=legend_elements, loc="lower right", fontsize=8.5)

    # Panel B: SHAP Beeswarm Distribution cho Top 20 đặc trưng
    ax2 = fig.add_subplot(1, 2, 2)
    plt.sca(ax2)
    shap.summary_plot(
        shap_values_xgb[:, top20_idx],
        X_hybrid[:, top20_idx],
        feature_names=top20_names,
        max_display=20,
        plot_type="dot",
        show=False,
        plot_size=None,
    )
    ax2.set_title("(B) SHAP Beeswarm Distribution Across 2,023 Compounds", fontweight="bold", fontsize=11.5)
    ax2.set_xlabel("SHAP Value (Contribution to Predicted log k_OH)", fontsize=10.5)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(os.path.join(FIG_DIR, "fig7_shap_global_beeswarm_bar.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ── BƯỚC 5: BẢN ĐỒ NHIỆT VỊ TRÍ PHẢN ỨNG 2D CẤP ĐỘ NGUYÊN TỬ (Fig 8) ────
    print("[5] Đang vẽ Fig 8: Bản đồ nhiệt vị trí tấn công của gốc HO• trên cấu trúc 2D (fig8_shap_2d_reactive_sites.png)...")
    showcase_molecules = [
        ("Phenol", "Oc1ccccc1", "Activating -OH (+M): Fast ortho/para HO• addition"),
        ("Aniline", "Nc1ccccc1", "Activating -NH2 (+M): Diffusion-controlled addition"),
        ("Toluene", "Cc1ccccc1", "Methyl (+I): Ring addition & benzylic H-abstraction"),
        ("Nitrobenzene", "O=[N+]([O-])c1ccccc1", "Deactivating -NO2 (-M,-I): Inhibits electrophilic HO•"),
        ("Trichloroethylene (TCE)", "ClC=C(Cl)Cl", "Halogenated Alkene: Addition to C=C retarded by -Cl"),
        ("Bisphenol A (BPA)", "CC(C)(c1ccc(O)cc1)c2ccc(O)cc2", "Endocrine Disruptor: Dual activated phenolic rings"),
        ("Ibuprofen", "CC(C)Cc1ccc(C(C)C(=O)O)cc1", "NSAID Drug: Isobutyl H-abstraction & aromatic ring"),
        ("Atrazine", "CCNc1nc(Cl)nc(NC(C)C)n1", "s-Triazine Herbicide: Deactivated ring, alkyl N-H/C-H attack"),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(18, 9.5))
    fig.suptitle(
        "Atom-Level SHAP Attribution Maps Highlighting Reactive Sites (Red = Activating, Blue = Deactivating) for HO• Attack",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    for idx_m, (name, smi, mech_note) in enumerate(showcase_molecules):
        r_i, c_i = divmod(idx_m, 4)
        ax = axes[r_i, c_i]

        fp_a = compute_morgan_fps([smi], radius=1, n_bits=n_bits)
        fp_cnt_a, maccs_a = compute_count_morgan_and_maccs([smi], radius=2, n_bits=1024)
        desc_a = compute_2d_descriptors([smi])
        env_a = np.array([[7.0, 25.0]], dtype=np.float32)
        x_a = np.hstack([fp_a, fp_cnt_a, maccs_a, desc_a, env_a]).astype(np.float32)
        pred_logk = float(xgb_model.predict(x_a)[0])

        img = render_molecule_shap_2d(
            smi,
            f"{name} (Pred log k_OH = {pred_logk:.2f})",
            explainer_xgb,
            compute_2d_descriptors,
            radius=1,
            n_bits=n_bits,
        )
        if img is not None:
            ax.imshow(img)
        ax.set_title(f"{name}\n{mech_note}", fontsize=9.5, fontweight="bold")
        ax.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(os.path.join(FIG_DIR, "fig8_shap_2d_reactive_sites.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ── BƯỚC 6: LOCAL SHAP WATERFALL PLOTS CHO 4 PHÂN TỬ TIÊU BIỂU (Fig 10) ──
    print("[6] Đang vẽ Fig 10: Biểu đồ Local SHAP Waterfall cho 4 phân tử đối lập cơ chế (fig10_shap_waterfall_local.png)...")
    waterfall_targets = [
        ("Phenol (Fast: -OH Activating)", "Oc1ccccc1"),
        ("Nitrobenzene (Slow: -NO2 Deactivating)", "O=[N+]([O-])c1ccccc1"),
        ("Ibuprofen (Emerging NSAID Drug)", "CC(C)Cc1ccc(C(C)C(=O)O)cc1"),
        ("Chloroform (Recalcitrant Halogenated DBP)", "ClC(Cl)Cl"),
    ]
    base_val = float(np.array(explainer_xgb.expected_value).reshape(-1)[0])

    fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.5))
    fig.suptitle(
        "Local SHAP Waterfall Decomposition (E[f(x)] → f(x)) Explaining Individual Pollutant Reactivity",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    for w_i, (w_title, w_smi) in enumerate(waterfall_targets):
        r_i, c_i = divmod(w_i, 2)
        ax = axes[r_i, c_i]

        fp_a = compute_morgan_fps([w_smi], radius=1, n_bits=n_bits)
        fp_cnt_a, maccs_a = compute_count_morgan_and_maccs([w_smi], radius=2, n_bits=1024)
        desc_a = compute_2d_descriptors([w_smi])
        env_a = np.array([[7.0, 25.0]], dtype=np.float32)
        x_a = np.hstack([fp_a, fp_cnt_a, maccs_a, desc_a, env_a]).astype(np.float32)

        sv = explainer_xgb.shap_values(x_a)[0]
        pred_v = float(xgb_model.predict(x_a)[0])

        # Chọn top 9 đặc trưng đóng góp mạnh nhất + gộp phần còn lại thành "Other features"
        order_abs = np.argsort(np.abs(sv))[::-1]
        top_k = order_abs[:9]
        other_sum = float(sv[order_abs[9:]].sum())

        labels_w = [pretty_feature_names[j] for j in top_k] + ["Other features (sum)"]
        vals_w = [float(sv[j]) for j in top_k] + [other_sum]

        # Vẽ từ dưới lên trên: bắt đầu từ base_val, cộng dồn tới pred_v
        labels_rev = labels_w[::-1]
        vals_rev = vals_w[::-1]
        cum = base_val
        starts = []
        for v in vals_rev:
            starts.append(cum)
            cum += v

        y_pos_w = np.arange(len(vals_rev))
        bar_cols = ["#d62728" if v >= 0 else "#1f77b4" for v in vals_rev]
        ax.barh(y_pos_w, vals_rev, left=starts, color=bar_cols, edgecolor="black", linewidth=0.5, height=0.62)
        ax.axvline(base_val, color="#555555", linestyle=":", lw=1.2, label=f"Base E[f(x)] = {base_val:.2f}")
        ax.axvline(pred_v, color="#111111", linestyle="--", lw=1.4, label=f"Predicted f(x) = {pred_v:.2f}")

        for yi, st, v in zip(y_pos_w, starts, vals_rev):
            end_x = st + v
            ha = "left" if v >= 0 else "right"
            offset = 0.02 if v >= 0 else -0.02
            ax.text(end_x + offset, yi, f"{v:+.3f}", va="center", ha=ha, fontsize=8.2, fontweight="bold")

        ax.set_yticks(y_pos_w)
        ax.set_yticklabels(labels_rev, fontsize=8.5)
        ax.set_xlabel("Predicted log k_OH (M⁻¹ s⁻¹)", fontsize=10)
        ax.set_title(f"{w_title}  |  f(x) = {pred_v:.2f}", fontweight="bold", fontsize=11)
        ax.legend(loc="lower right", fontsize=8.5)
        ax.grid(axis="x", alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(os.path.join(FIG_DIR, "fig10_shap_waterfall_local.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ── BƯỚC 7: ĐỐI CHIẾU CƠ CHẾ TREESHAP (XGBOOST) VS. GRADIENTSHAP (DNN) (Fig 11) ──
    print("[7] Đang vẽ Fig 11: Đối chiếu TreeSHAP (XGBoost) vs. GradientSHAP (DNN) (fig11_shap_xgb_vs_dnn_comparison.png)...")
    from scipy.stats import spearmanr

    shap_xgb_te = shap_values_xgb[idx_te]
    imp_xgb_te = np.abs(shap_xgb_te).mean(axis=0)
    imp_dnn_te = np.abs(shap_values_dnn_te).mean(axis=0)

    # Chuẩn hóa tỷ trọng tương đối (%) để so sánh trực tiếp 2 kiến trúc khác nhau
    imp_xgb_norm = imp_xgb_te / max(imp_xgb_te.sum(), 1e-8) * 100.0
    imp_dnn_norm = imp_dnn_te / max(imp_dnn_te.sum(), 1e-8) * 100.0

    top15_idx = top25_idx[:15]
    top15_labels = [pretty_feature_names[i] for i in top15_idx]

    # Tính tương quan Spearman trên top 100 đặc trưng có hoạt tính cao nhất
    top100_union = np.argsort(imp_xgb_norm + imp_dnn_norm)[::-1][:100]
    rho_imp, p_imp = spearmanr(imp_xgb_norm[top100_union], imp_dnn_norm[top100_union])

    # Tính độ tương đồng cơ chế thực sự ở cấp độ vector đặc trưng cho từng phân tử (Cosine Similarity trên Top-100 features)
    sx_top = shap_xgb_te[:, top100_union]
    sd_top = shap_values_dnn_te[:, top100_union]
    norms_x = np.linalg.norm(sx_top, axis=1)
    norms_d = np.linalg.norm(sd_top, axis=1)
    cos_sims = np.divide(
        np.sum(sx_top * sd_top, axis=1),
        norms_x * norms_d,
        out=np.zeros(len(sx_top), dtype=np.float64),
        where=(norms_x * norms_d) > 1e-12,
    )
    mean_cos = float(np.mean(cos_sims))
    median_cos = float(np.median(cos_sims))

    # Tổng đóng góp SHAP mỗi phân tử (chính là độ lệch dự đoán f(x) - E[f(x)] theo tiên đề Efficiency)
    mol_sum_xgb = shap_xgb_te.sum(axis=1)
    mol_sum_dnn = shap_values_dnn_te.sum(axis=1)
    r_pred_shift = float(np.corrcoef(mol_sum_xgb, mol_sum_dnn)[0, 1])

    df_cmp_shap = pd.DataFrame(
        {
            "Rank_XGB": np.arange(1, 16),
            "Feature": top15_labels,
            "TreeSHAP_XGB_Share_Pct": np.round(imp_xgb_norm[top15_idx], 3),
            "GradientSHAP_DNN_Share_Pct": np.round(imp_dnn_norm[top15_idx], 3),
        }
    )
    df_cmp_summary = pd.DataFrame(
        [
            {"Metric": "Global Top-100 Feature Importance Spearman rho", "Value": round(float(rho_imp), 4), "Note": f"p = {p_imp:.2e}"},
            {"Metric": "Per-Molecule SHAP Vector Cosine Similarity (Mean)", "Value": round(mean_cos, 4), "Note": "True feature-level attribution alignment on Top-100 features"},
            {"Metric": "Per-Molecule SHAP Vector Cosine Similarity (Median)", "Value": round(median_cos, 4), "Note": "Robust median across Hold-Out Test set"},
            {"Metric": "Prediction-Shift Pearson r (sum SHAP = f(x) - E[f])", "Value": round(r_pred_shift, 4), "Note": "Output prediction agreement between XGBoost and DNN"},
        ]
    )
    with pd.ExcelWriter(os.path.join(TAB_DIR, "shap_xgb_vs_dnn_comparison.xlsx"), engine="openpyxl") as writer:
        df_cmp_shap.to_excel(writer, sheet_name="Top15_Feature_Shares", index=False)
        df_cmp_summary.to_excel(writer, sheet_name="Consistency_Metrics", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.5))
    fig.suptitle(
        "Cross-Architecture Mechanistic Consistency: TreeSHAP (XGBoost) vs. GradientSHAP (DNN) on Test Set",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )

    ax = axes[0]
    y_p = np.arange(15)[::-1]
    h_bar = 0.36
    ax.barh(y_p + h_bar / 2, imp_xgb_norm[top15_idx], height=h_bar, color="#1f77b4", label="TreeSHAP (XGBoost)")
    ax.barh(y_p - h_bar / 2, imp_dnn_norm[top15_idx], height=h_bar, color="#ff7f0e", label="GradientSHAP (DNN)")
    ax.set_yticks(y_p)
    ax.set_yticklabels(top15_labels, fontsize=8.8)
    ax.set_xlabel("Relative Attribution Share (% of Total |SHAP|)")
    ax.set_title(f"(A) Top-15 Feature Importance Agreement (Spearman ρ = {rho_imp:.3f})", fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(axis="x", alpha=0.25)

    ax = axes[1]
    ax.hist(cos_sims, bins=24, color="#2ca02c", alpha=0.78, edgecolor="black", linewidth=0.5)
    ax.axvline(mean_cos, color="#d62728", linestyle="--", lw=1.8, label=f"Mean Cosine Sim = {mean_cos:.3f}")
    ax.axvline(median_cos, color="#1f77b4", linestyle="-.", lw=1.8, label=f"Median Cosine Sim = {median_cos:.3f}")
    ax.set_xlabel("Per-Molecule Feature-Vector Cosine Similarity (TreeSHAP vs. GradientSHAP)")
    ax.set_ylabel("Number of Test Compounds")
    ax.set_title(f"(B) Per-Molecule Attribution Alignment (Pred-Shift r = {r_pred_shift:.3f})", fontweight="bold")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig11_shap_xgb_vs_dnn_comparison.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(
        f"  -> Đối chiếu TreeSHAP vs. GradientSHAP: Spearman ρ(top-100) = {rho_imp:.3f} (p={p_imp:.2e}) | "
        f"Per-molecule Vector Cosine Sim: mean={mean_cos:.3f}, median={median_cos:.3f} | "
        f"Prediction-Shift Pearson r = {r_pred_shift:.3f}"
    )
    print("✅ HOÀN TẤT GIAI ĐOẠN 5 (v2.0 - GLOBAL, WATERFALL, 2D MAPS & XGB-VS-DNN SHAP)!")


if __name__ == "__main__":
    main()

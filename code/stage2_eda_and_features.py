# -*- coding: utf-8 -*-
"""
GIAI ĐOẠN 2: PHÂN TÍCH KHÁM PHÁ DỮ LIỆU (EDA) & TRÍCH XUẤT ĐẶC TRƯNG PHÂN TỬ (FEATURE ENGINEERING)
Đề tài: Ứng dụng học máy trong dự đoán động học phản ứng phân hủy các chất độc hại hữu cơ với gốc hydroxyl

Chức năng:
1. Đọc dữ liệu chuẩn hóa từ `data/data_train_ML.xlsx` (Compound_Level_2023 & Condition_Level_3900).
2. Phân loại nhóm chức hóa học chuẩn (Macro Functional Classes) bằng RDKit SMARTS.
3. Thực hiện EDA và xuất bộ biểu đồ chất lượng xuất bản (Publication-ready figures):
   - fig1_eda_distributions.png: Phân bố log k_OH, Delta G‡, MW, pH, Nhiệt độ T, và phân bố theo nhóm chất.
   - fig2_chemical_space_projection.png: Không gian hóa học 2D (PCA & t-SNE) theo nguồn dữ liệu và hoạt tính.
   - fig3_descriptor_correlation.png: Ma trận tương quan giữa các chỉ số hóa lý 2D RDKit và log k_OH / Delta G‡.
4. Trích xuất đặc trưng phân tử đa cấu hình:
   - Morgan Fingerprints (ECFP) với bán kính r in {1, 2} và nBits in {1024, 2048, 4050}.
   - 20 chỉ số mô tả hóa lý & điện tích 2D RDKit (Physicochemical & Gasteiger Charge Descriptors).
   - Lưu cache đặc trưng (.npz) phục vụ huấn luyện nhanh cho Giai đoạn 3, 4, 5, 6.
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
import seaborn as sns

from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs, Descriptors, MACCSkeys, rdFingerprintGenerator, rdMolDescriptors
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

# Cấu hình thẩm mỹ biểu đồ chuẩn bài báo khoa học
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
plt.rcParams["axes.edgecolor"] = "#333333"
plt.rcParams["axes.linewidth"] = 0.8

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")
TAB_DIR = os.path.join(RESULTS_DIR, "tables")
FEAT_CACHE_DIR = os.path.join(RESULTS_DIR, "features_cache")

for d in [RESULTS_DIR, FIG_DIR, TAB_DIR, FEAT_CACHE_DIR]:
    os.makedirs(d, exist_ok=True)


# ── 1. Phân loại nhóm chức hóa học bằng SMARTS (Macro Functional Class) ───────
SMARTS_PATTERNS = [
    ("Organosulfur / Thiol", "[#16]"),
    ("Nitro / Nitroso Aromatic", "[$([c]([N+](=O)[O-])),$([c](N=O))]"),
    ("Halogenated Organic", "[F,Cl,Br,I]"),
    ("Phenol / Hydroxyarene", "[OX2H][c]"),
    ("Aniline / Aromatic Amine", "[NX3;H2,H1,H0;!$(NC=O)][c]"),
    ("N/O-Heterocycle", "[n,o]"),
    ("Carboxylic Acid / Ester", "[CX3](=O)[OX2H1,OX2H0]"),
    ("Carbonyl (Aldehyde/Ketone/Amide)", "[CX3]=[OX1]"),
    ("Aromatic Hydrocarbon / Ether", "c"),
    ("Aliphatic Amine", "[NX3;H2,H1,H0;!$(NC=O)]"),
    ("Aliphatic Alcohol / Ether", "[OX2]"),
    ("Aliphatic / Alkene / Alkane", "[CX4,CX3]"),
]
COMPILED_SMARTS = [(name, Chem.MolFromSmarts(pat)) for name, pat in SMARTS_PATTERNS]


def classify_functional_group(smiles: str) -> str:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return "Other Organic"
    for name, pat in COMPILED_SMARTS:
        if pat is not None and mol.HasSubstructMatch(pat):
            return name
    return "Other Organic"


# ── 2. Trích xuất 20 chỉ số mô tả hóa lý & điện tích 2D RDKit ────────────────
DESCRIPTOR_NAMES = [
    "MW",
    "MolLogP",
    "TPSA",
    "MolMR",
    "NumHDonors",
    "NumHAcceptors",
    "NumRotatableBonds",
    "NumAromaticRings",
    "NumAliphaticRings",
    "RingCount",
    "FractionCSP3",
    "HeavyAtomCount",
    "NumHeteroatoms",
    "NumValenceElectrons",
    "BertzCT",
    "HallKierAlpha",
    "LabuteASA",
    "MaxPartialCharge",
    "MinPartialCharge",
    "MaxAbsPartialCharge",
]


def compute_2d_descriptors(smiles_list):
    """Tính 20 chỉ số hóa lý 2D từ danh sách SMILES, xử lý an toàn NaN/Inf."""
    rows = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            rows.append([0.0] * len(DESCRIPTOR_NAMES))
            continue
        try:
            AllChem.ComputeGasteigerCharges(mol)
            charges = [
                float(mol.GetAtomWithIdx(i).GetProp("_GasteigerCharge"))
                for i in range(mol.GetNumAtoms())
                if mol.GetAtomWithIdx(i).HasProp("_GasteigerCharge")
            ]
            charges = [c for c in charges if np.isfinite(c)]
            max_q = max(charges) if charges else 0.0
            min_q = min(charges) if charges else 0.0
            max_abs_q = max(abs(max_q), abs(min_q))
        except Exception:
            max_q, min_q, max_abs_q = 0.0, 0.0, 0.0

        vals = [
            Descriptors.MolWt(mol),
            Descriptors.MolLogP(mol),
            Descriptors.TPSA(mol),
            Descriptors.MolMR(mol),
            rdMolDescriptors.CalcNumHBD(mol),
            rdMolDescriptors.CalcNumHBA(mol),
            rdMolDescriptors.CalcNumRotatableBonds(mol),
            rdMolDescriptors.CalcNumAromaticRings(mol),
            rdMolDescriptors.CalcNumAliphaticRings(mol),
            rdMolDescriptors.CalcNumRings(mol),
            rdMolDescriptors.CalcFractionCSP3(mol),
            Descriptors.HeavyAtomCount(mol),
            rdMolDescriptors.CalcNumHeteroatoms(mol),
            Descriptors.NumValenceElectrons(mol),
            Descriptors.BertzCT(mol),
            Descriptors.HallKierAlpha(mol),
            Descriptors.LabuteASA(mol),
            max_q,
            min_q,
            max_abs_q,
        ]
        vals = [float(v) if np.isfinite(v) else 0.0 for v in vals]
        rows.append(vals)
    return np.array(rows, dtype=np.float32)


# ── 3. Trích xuất Morgan Fingerprints (ECFP) đa bán kính & đa số bit ──────────
def compute_morgan_fps(smiles_list, radius=1, n_bits=4050):
    """Sinh ma trận nhị phân Morgan Fingerprints (n_samples, n_bits)."""
    try:
        gen = Chem.rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
        use_gen = True
    except AttributeError:
        use_gen = False

    fps = np.zeros((len(smiles_list), n_bits), dtype=np.float32)
    for idx, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            continue
        if use_gen:
            fps[idx] = gen.GetFingerprintAsNumPy(mol).astype(np.float32)
        else:
            bv = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
            arr = np.zeros(n_bits, dtype=np.float32)
            DataStructs.ConvertToNumpyArray(bv, arr)
            fps[idx] = arr
    return fps


def compute_count_morgan_and_maccs(smiles_list, radius=2, n_bits=1024):
    """
    Trích xuất thêm:
    - Count Morgan Fingerprints (log1p-transformed, 1024 chiều): Nắm bắt số lượng nhóm chức lặp lại (-CH2-, -Cl, -OH).
    - MACCS Structural Keys (167 chiều): Bộ khóa cấu trúc hóa học kinh điển.
    """
    gen_cnt = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    fp_cnt = np.zeros((len(smiles_list), n_bits), dtype=np.float32)
    maccs = np.zeros((len(smiles_list), 167), dtype=np.float32)
    for idx, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            continue
        fp_cnt[idx] = np.log1p(gen_cnt.GetCountFingerprintAsNumPy(mol).astype(np.float32))
        maccs[idx] = np.array(list(MACCSkeys.GenMACCSKeys(mol)), dtype=np.float32)
    return fp_cnt, maccs


# ── 4. Vẽ biểu đồ EDA & Không gian Hóa học ────────────────────────────────────
def plot_eda_figures(df_comp, df_cond, desc_comp, fp_2048):
    print("  -> Đang vẽ Fig 1: Phân bố thống kê dữ liệu (fig1_eda_distributions.png)...")
    fig, axes = plt.subplots(2, 3, figsize=(18, 10.5))
    fig.suptitle(
        "Exploratory Data Analysis (EDA) of the Expanded Hydroxyl Radical (HO•) Kinetic Dataset\n"
        f"(2,023 Unique Organic Compounds | 3,900 Multi-Condition Kinetic Records)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Phân bố log k_OH
    ax = axes[0, 0]
    sns.histplot(df_comp["Mean_log_kOH"], bins=35, kde=True, color="#1f77b4", edgecolor="white", ax=ax)
    ax.axvline(df_comp["Mean_log_kOH"].mean(), color="#d62728", linestyle="--", lw=1.8,
               label=f"Mean = {df_comp['Mean_log_kOH'].mean():.2f}")
    ax.set_title("(A) Distribution of Rate Constant log k_OH", fontweight="bold", fontsize=11)
    ax.set_xlabel("log k_OH (M⁻¹ s⁻¹)")
    ax.set_ylabel("Number of Compounds")
    ax.legend()
    ax.grid(alpha=0.25)

    # Panel B: Phân bố Delta G‡
    ax = axes[0, 1]
    sns.histplot(df_comp["Mean_Delta_G_dagger_kcal_mol"], bins=35, kde=True, color="#2ca02c", edgecolor="white", ax=ax)
    ax.axvline(df_comp["Mean_Delta_G_dagger_kcal_mol"].mean(), color="#d62728", linestyle="--", lw=1.8,
               label=f"Mean = {df_comp['Mean_Delta_G_dagger_kcal_mol'].mean():.2f} kcal/mol")
    ax.set_title("(B) Gibbs Activation Energy ΔG‡ (Eyring Eq.)", fontweight="bold", fontsize=11)
    ax.set_xlabel("ΔG‡ (kcal/mol)")
    ax.set_ylabel("Number of Compounds")
    ax.legend()
    ax.grid(alpha=0.25)

    # Panel C: Phân bố Khối lượng phân tử MW vs log k_OH
    ax = axes[0, 2]
    sc = ax.scatter(
        df_comp["MW"],
        df_comp["Mean_log_kOH"],
        c=df_comp["Mean_Delta_G_dagger_kcal_mol"],
        cmap="viridis_r",
        alpha=0.65,
        s=22,
        edgecolors="none",
    )
    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label("ΔG‡ (kcal/mol)", fontsize=9)
    ax.set_title("(C) Molecular Weight vs. log k_OH", fontweight="bold", fontsize=11)
    ax.set_xlabel("Molecular Weight (g/mol)")
    ax.set_ylabel("log k_OH (M⁻¹ s⁻¹)")
    ax.set_xlim(0, min(850, df_comp["MW"].max() + 20))
    ax.grid(alpha=0.25)

    # Panel D: Phân bố pH và Nhiệt độ trong tập Condition_Level_3900
    ax = axes[1, 0]
    sns.histplot(df_cond["pH"], bins=26, color="#9467bd", edgecolor="white", ax=ax)
    ax.set_title("(D) Experimental pH Distribution (3,900 Records)", fontweight="bold", fontsize=11)
    ax.set_xlabel("Solution pH")
    ax.set_ylabel("Record Count")
    ax.grid(alpha=0.25)

    # Panel E: Phân bố nhiệt độ thực nghiệm
    ax = axes[1, 1]
    sns.histplot(df_cond["Temp_C"], bins=25, color="#ff7f0e", edgecolor="white", ax=ax)
    ax.set_title("(E) Temperature Distribution (3°C – 85°C)", fontweight="bold", fontsize=11)
    ax.set_xlabel("Temperature (°C)")
    ax.set_ylabel("Record Count")
    ax.grid(alpha=0.25)

    # Panel F: Boxplot log k_OH theo nhóm chức hóa học (Macro Class)
    ax = axes[1, 2]
    order = (
        df_comp.groupby("Macro_Class")["Mean_log_kOH"]
        .median()
        .sort_values(ascending=True)
        .index.tolist()
    )
    sns.boxplot(
        data=df_comp,
        y="Macro_Class",
        x="Mean_log_kOH",
        order=order,
        palette="Spectral",
        ax=ax,
        fliersize=2,
    )
    ax.set_title("(F) Reactivity Across Functional Classes", fontweight="bold", fontsize=11)
    ax.set_xlabel("log k_OH (M⁻¹ s⁻¹)")
    ax.set_ylabel("")
    ax.tick_params(axis="y", labelsize=8.5)
    ax.grid(alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig1_path = os.path.join(FIG_DIR, "fig1_eda_distributions.png")
    plt.savefig(fig1_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ── Fig 2: Chemical Space Projection (PCA & t-SNE) ────────────────────────
    print("  -> Đang vẽ Fig 2: Không gian hóa học 2D PCA & t-SNE (fig2_chemical_space_projection.png)...")
    pca = PCA(n_components=2, random_state=42)
    coords_pca = pca.fit_transform(StandardScaler().fit_transform(desc_comp))

    tsne = TSNE(n_components=2, perplexity=35, random_state=42, init="pca", learning_rate="auto")
    coords_tsne = tsne.fit_transform(fp_2048)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))
    fig.suptitle(
        "Chemical Space Visualization of 2,023 Organic Pollutants",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )

    # Panel A: PCA trên 20 RDKit Descriptors tô màu theo nguồn dữ liệu
    ax = axes[0]
    src_labels = []
    for _, r in df_comp.iterrows():
        if r["In_Other_PDFs"]:
            src_labels.append("NotebookLM Classical PDFs (New/Cross-val)")
        elif r["In_Liu_2025"] and not r["In_Zhong_2021"]:
            src_labels.append("Liu et al. (2025, ES&T)")
        else:
            src_labels.append("Zhong et al. (2021, CEJ)")
    df_comp["Primary_Source_Group"] = src_labels

    palette_src = {
        "Zhong et al. (2021, CEJ)": "#1f77b4",
        "Liu et al. (2025, ES&T)": "#2ca02c",
        "NotebookLM Classical PDFs (New/Cross-val)": "#d62728",
    }
    for label, color in palette_src.items():
        mask = df_comp["Primary_Source_Group"] == label
        ax.scatter(
            coords_pca[mask, 0],
            coords_pca[mask, 1],
            c=color,
            label=f"{label} (n={mask.sum()})",
            alpha=0.65,
            s=22,
            edgecolors="none",
        )
    ax.set_title(
        f"(A) Physicochemical Descriptor Space (PCA: {pca.explained_variance_ratio_.sum()*100:.1f}% var)",
        fontweight="bold",
        fontsize=11,
    )
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    ax.legend(fontsize=8.5, loc="upper right")
    ax.grid(alpha=0.25)

    # Panel B: t-SNE trên Morgan Fingerprints tô màu theo log k_OH
    ax = axes[1]
    sc2 = ax.scatter(
        coords_tsne[:, 0],
        coords_tsne[:, 1],
        c=df_comp["Mean_log_kOH"],
        cmap="plasma",
        alpha=0.75,
        s=22,
        edgecolors="none",
    )
    cbar2 = plt.colorbar(sc2, ax=ax)
    cbar2.set_label("log k_OH (M⁻¹ s⁻¹)", fontsize=10)
    ax.set_title("(B) Structural Fingerprint Space (t-SNE on ECFP4-2048)", fontweight="bold", fontsize=11)
    ax.set_xlabel("t-SNE Dimension 1")
    ax.set_ylabel("t-SNE Dimension 2")
    ax.grid(alpha=0.25)

    plt.tight_layout()
    fig2_path = os.path.join(FIG_DIR, "fig2_chemical_space_projection.png")
    plt.savefig(fig2_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ── Fig 3: Ma trận tương quan 20 Descriptors vs log k_OH & Delta G‡ ───────
    print("  -> Đang vẽ Fig 3: Ma trận tương quan đặc trưng hóa lý (fig3_descriptor_correlation.png)...")
    df_corr_in = pd.DataFrame(desc_comp, columns=DESCRIPTOR_NAMES)
    df_corr_in["log_kOH"] = df_comp["Mean_log_kOH"].values
    df_corr_in["Delta_G_dagger"] = df_comp["Mean_Delta_G_dagger_kcal_mol"].values
    corr_mat = df_corr_in.corr()

    fig, ax = plt.subplots(figsize=(13, 10.5))
    sns.heatmap(
        corr_mat,
        cmap="coolwarm",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 7.5},
        cbar_kws={"label": "Pearson Correlation Coefficient (r)"},
        ax=ax,
    )
    ax.set_title(
        "Pearson Correlation Matrix of 20 RDKit 2D Descriptors and Kinetic Targets (log k_OH, ΔG‡)",
        fontweight="bold",
        fontsize=12,
        pad=12,
    )
    plt.tight_layout()
    fig3_path = os.path.join(FIG_DIR, "fig3_descriptor_correlation.png")
    plt.savefig(fig3_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    print("=" * 80)
    print("GIAI ĐOẠN 2: EDA & TRÍCH XUẤT ĐẶC TRƯNG PHÂN TỬ (FEATURE ENGINEERING)")
    print("=" * 80)

    train_xlsx = os.path.join(DATA_DIR, "data_train_ML.xlsx")
    df_comp = pd.read_excel(train_xlsx, sheet_name="Compound_Level_2023")
    df_cond = pd.read_excel(train_xlsx, sheet_name="Condition_Level_3900")

    print(f"[1] Đã tải dữ liệu: {len(df_comp):,} hợp chất duy nhất | {len(df_cond):,} bản ghi đa điều kiện.")

    # Phân loại nhóm chức hóa học bằng SMARTS
    df_comp["Macro_Class"] = [classify_functional_group(s) for s in df_comp["Canonical_SMILES"]]
    df_cond["Macro_Class"] = [classify_functional_group(s) for s in df_cond["Canonical_SMILES"]]

    # Tính 20 chỉ số mô tả hóa lý 2D RDKit
    print("[2] Đang tính toán 20 chỉ số hóa lý & điện tích Gasteiger 2D RDKit...")
    desc_comp = compute_2d_descriptors(df_comp["Canonical_SMILES"].tolist())
    desc_cond = compute_2d_descriptors(df_cond["Canonical_SMILES"].tolist())

    # Lưu bảng thống kê EDA theo nhóm chức
    class_summary = (
        df_comp.groupby("Macro_Class")
        .agg(
            Count=("Compound_ID", "count"),
            Mean_MW=("MW", "mean"),
            Mean_log_kOH=("Mean_log_kOH", "mean"),
            Std_log_kOH=("Mean_log_kOH", "std"),
            Mean_Delta_G=("Mean_Delta_G_dagger_kcal_mol", "mean"),
        )
        .reset_index()
        .sort_values("Count", ascending=False)
    )
    class_summary.to_excel(os.path.join(TAB_DIR, "eda_functional_class_summary.xlsx"), index=False)
    print("  -> Đã xuất bảng phân bố nhóm chức: results/tables/eda_functional_class_summary.xlsx")

    # Tính Morgan Fingerprints đa cấu hình: r in {1, 2}, nBits in {1024, 2048, 4050}
    print("[3] Đang trích xuất Morgan Fingerprints (ECFP) đa bán kính & đa chiều bit...")
    fp_configs = [
        (1, 1024),
        (1, 2048),
        (1, 4050),
        (2, 1024),
        (2, 2048),
        (2, 4050),
    ]
    fp_comp_dict = {}
    fp_sparsity_rows = []

    for r, nbits in fp_configs:
        key = f"r{r}_b{nbits}"
        fps = compute_morgan_fps(df_comp["Canonical_SMILES"].tolist(), radius=r, n_bits=nbits)
        fp_comp_dict[key] = fps
        active_bits_per_mol = fps.sum(axis=1).mean()
        occupied_cols = (fps.sum(axis=0) > 0).sum()
        fp_sparsity_rows.append(
            {
                "Config": key,
                "Radius": r,
                "nBits": nbits,
                "Avg_Active_Bits_Per_Molecule": round(float(active_bits_per_mol), 2),
                "Total_Occupied_Bit_Positions": int(occupied_cols),
                "Occupancy_Ratio_Pct": round(float(occupied_cols / nbits * 100), 2),
            }
        )
        print(
            f"    - ECFP ({key}): shape={fps.shape}, Avg active bits/mol={active_bits_per_mol:.1f}, "
            f"Occupied positions={occupied_cols}/{nbits} ({occupied_cols/nbits*100:.1f}%)"
        )

    pd.DataFrame(fp_sparsity_rows).to_excel(
        os.path.join(TAB_DIR, "fingerprint_occupancy_analysis.xlsx"), index=False
    )

    # Trích xuất Morgan FP cho tập Condition_Level_3900 (dùng cấu hình chuẩn r=1, 4050 và r=2, 2048)
    print("[4] Đang trích xuất đặc trưng cho tập đa điều kiện Condition_Level_3900 (SMILES + pH + T)...")
    fp_cond_r1_4050 = compute_morgan_fps(df_cond["Canonical_SMILES"].tolist(), radius=1, n_bits=4050)
    fp_cond_r2_2048 = compute_morgan_fps(df_cond["Canonical_SMILES"].tolist(), radius=2, n_bits=2048)

    # Vẽ biểu đồ EDA
    print("[5] Đang xuất các biểu đồ phân tích khám phá dữ liệu (EDA)...")
    plot_eda_figures(df_comp, df_cond, desc_comp, fp_comp_dict["r2_b2048"])

    # Lưu cache đặc trưng để Giai đoạn 3-6 dùng trực tiếp
    print("[6] Đang trích xuất Count Morgan FP (1024), MACCS Keys (167) và lưu cache vào results/features_cache/...")
    fp_cnt_comp, maccs_comp = compute_count_morgan_and_maccs(
        df_comp["Canonical_SMILES"].tolist(), radius=2, n_bits=1024
    )
    env_comp = df_comp[["Mean_pH", "Mean_Temp_C"]].values.astype(np.float32)

    np.savez_compressed(
        os.path.join(FEAT_CACHE_DIR, "compound_level_features.npz"),
        desc_2d=desc_comp,
        descriptor_names=np.array(DESCRIPTOR_NAMES),
        fp_cnt_1024=fp_cnt_comp,
        maccs_167=maccs_comp,
        env_pH_Temp=env_comp,
        y_log_kOH=df_comp["Mean_log_kOH"].values.astype(np.float32),
        y_delta_G=df_comp["Mean_Delta_G_dagger_kcal_mol"].values.astype(np.float32),
        **fp_comp_dict,
    )

    env_cond = df_cond[["pH", "Temp_C"]].values.astype(np.float32)
    np.savez_compressed(
        os.path.join(FEAT_CACHE_DIR, "condition_level_features.npz"),
        desc_2d=desc_cond,
        env_pH_Temp=env_cond,
        r1_b4050=fp_cond_r1_4050,
        r2_b2048=fp_cond_r2_2048,
        y_log_kOH=df_cond["log_kOH"].values.astype(np.float32),
        y_delta_G=df_cond["Delta_G_dagger_kcal_mol"].values.astype(np.float32),
    )

    # Lưu dataframe đã bổ sung Macro_Class
    df_comp.to_pickle(os.path.join(FEAT_CACHE_DIR, "df_comp_enriched.pkl"))
    df_cond.to_pickle(os.path.join(FEAT_CACHE_DIR, "df_cond_enriched.pkl"))

    print("✅ HOÀN TẤT GIAI ĐOẠN 2 (EDA & FEATURE ENGINEERING)!")


if __name__ == "__main__":
    main()

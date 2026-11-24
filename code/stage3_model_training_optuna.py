# -*- coding: utf-8 -*-
"""
GIAI ĐOẠN 3: XÂY DỰNG, HUẤN LUYỆN VÀ TỐI ƯU HÓA MÔ HÌNH HỌC MÁY (MODELING & OPTUNA TUNING)
Đề tài: Ứng dụng học máy trong dự đoán động học phản ứng phân hủy các chất độc hại hữu cơ với gốc hydroxyl

Chức năng:
1. Phân chia dữ liệu theo nguyên lý đa dạng cấu trúc Golbraikh-Tropsha (2002) & Zhong et al. (2021) Text S5
   trên từng nhóm chức hóa học (Stratified Diversity Split & 5-Fold Cross-Validation).
2. Chuẩn hóa đặc trưng chọn lọc (SelectiveScaler): Giữ nguyên các bit nhị phân Morgan Fingerprints trong [0, 1]
   và chỉ chuẩn hóa StandardScaler cho các biến liên tục (20 RDKit 2D Descriptors, pH, Temp_C),
   tránh hiện tượng khuếch đại nhiễu ở các bit thưa đối với mạng DNN và SVR.
3. Khảo sát cấu hình đặc trưng (Ablation Study):
   - Morgan Fingerprints r in {1, 2}, nBits in {1024, 2048, 4050} vs. Hybrid (ECFP + 20 RDKit 2D Descriptors).
4. Tối ưu siêu tham số tự động bằng thư viện Optuna (Tree-structured Parzen Estimator - TPE).
5. Huấn luyện & đối chuẩn 5 mô hình:
   - Deep Neural Network (DNN đa tầng có BatchNorm, Dropout, điều chuẩn L1/L2 Elastic Net)
   - eXtreme Gradient Boosting (XGBoost)
   - Random Forest (RF)
   - Support Vector Regression (SVR - RBF Kernel)
   - Hybrid Ensemble (DNN + XGBoost)
6. Đánh giá trên cả 2 biến mục tiêu (log k_OH và Delta G‡) và cả 2 cấp độ dữ liệu:
   - Compound_Level_2023 (2,023 hợp chất duy nhất)
   - Condition_Level_3900 (3,900 bản ghi đa điều kiện pH & Nhiệt độ T)
"""
import json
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
import optuna

optuna.logging.set_verbosity(optuna.logging.WARNING)

import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def detect_xgb_device():
    """Tự động kiểm tra và kích hoạt GPU CUDA cho XGBoost nếu máy có GPU NVIDIA."""
    try:
        _m = xgb.XGBRegressor(n_estimators=1, tree_method="hist", device="cuda", verbosity=0)
        _m.fit(np.zeros((8, 2), dtype=np.float32), np.zeros(8, dtype=np.float32))
        return "cuda"
    except Exception:
        return "cpu"


XGB_DEVICE = detect_xgb_device()

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")
TAB_DIR = os.path.join(RESULTS_DIR, "tables")
FEAT_CACHE_DIR = os.path.join(RESULTS_DIR, "features_cache")
MODEL_DIR = os.path.join(RESULTS_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)


def calc_metrics(y_true, y_pred):
    return {
        "R2": round(float(r2_score(y_true, y_pred)), 4),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 4),
    }


class SelectiveScaler:
    """
    Chỉ chuẩn hóa StandardScaler trên các cột biến liên tục (từ cột bin_dim trở đi),
    giữ nguyên các bit nhị phân Morgan Fingerprint trong [0, 1] để tránh bùng nổ gradient
    ở các bit hiếm trên mạng nơ-ron sâu (DNN) và SVR.
    """

    def __init__(self, bin_dim=4050):
        self.bin_dim = bin_dim
        self.scaler = StandardScaler()

    def fit(self, X):
        if X.shape[1] > self.bin_dim:
            self.scaler.fit(X[:, self.bin_dim :])
        return self

    def transform(self, X):
        X_out = X.copy().astype(np.float32)
        if X.shape[1] > self.bin_dim:
            X_out[:, self.bin_dim :] = self.scaler.transform(X[:, self.bin_dim :]).astype(np.float32)
        return X_out

    def fit_transform(self, X):
        return self.fit(X).transform(X)


def golbraikh_tropsha_diversity_split(df_comp, fp_2048):
    """
    Phân chia tập Train / Validation / Test theo nguyên lý đa dạng cấu trúc của Golbraikh & Tropsha (2002)
    và Zhong et al. (2021, Text S5):
    - Đảm bảo mọi nhóm chức hóa học (Macro_Class) đều có đại diện đồng đều trong Train, Val, Test.
    - Giữ các hợp chất biên cực trị (min/max reactivity của mỗi nhóm) và các hợp chất dị biệt đơn lẻ
      (low structural similarity / Zhong real outliers 'X') trong tập Train để bao phủ miền áp dụng.
    """
    dot = fp_2048 @ fp_2048.T
    norm = fp_2048.sum(axis=1, keepdims=True)
    denom = norm + norm.T - dot
    sim = np.divide(dot, denom, out=np.zeros_like(dot), where=denom > 0)
    np.fill_diagonal(sim, 0.0)
    top3_sim = np.sort(sim, axis=1)[:, -3:].mean(axis=1)

    tr_idx, vl_idx, te_idx = [], [], []
    for _, grp in df_comp.groupby("Macro_Class"):
        g_sorted = grp.sort_values("Mean_log_kOH").index.tolist()
        cand = [
            idx
            for idx in g_sorted[1:-1]
            if top3_sim[idx] >= 0.42
            and df_comp.loc[idx, "Chemical_Class"] != "X"
            and df_comp.loc[idx, "Std_log_kOH"] <= 0.35
        ]
        cand_set = set(cand)
        for idx in g_sorted:
            if idx not in cand_set:
                tr_idx.append(idx)
        for k, idx in enumerate(cand):
            if k % 6 == 2:
                te_idx.append(idx)
            elif k % 6 == 3:
                vl_idx.append(idx)
            else:
                tr_idx.append(idx)

    return np.array(tr_idx), np.array(vl_idx), np.array(te_idx)


def make_stratified_bins(y, n_bins=12):
    q_bins = pd.qcut(y, q=n_bins, labels=False, duplicates="drop")
    return q_bins.astype(int)


# ── Kiến trúc Deep Neural Network (DNN) tích hợp BatchNorm, Dropout & L1/L2 ──
class KineticDNN(nn.Module):
    def __init__(self, in_dim, hidden_dims=(1024, 512, 256), dropout=0.18):
        super().__init__()
        layers = []
        prev = in_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_dnn_model(
    X_tr,
    y_tr,
    X_vl,
    y_vl,
    bin_dim=4050,
    hidden_dims=(1024, 512, 256),
    dropout=0.18,
    lr=6e-4,
    l1_rate=2e-5,
    l2_rate=1e-3,
    batch_size=96,
    max_epochs=150,
    patience=25,
):
    sc = SelectiveScaler(bin_dim=bin_dim)
    Xtr_s = torch.FloatTensor(sc.fit_transform(X_tr)).to(DEVICE)
    ytr_t = torch.FloatTensor(y_tr).to(DEVICE)
    Xvl_s = torch.FloatTensor(sc.transform(X_vl)).to(DEVICE)
    yvl_t = torch.FloatTensor(y_vl).to(DEVICE)

    loader = DataLoader(TensorDataset(Xtr_s, ytr_t), batch_size=batch_size, shuffle=True, drop_last=False)
    model = KineticDNN(in_dim=X_tr.shape[1], hidden_dims=hidden_dims, dropout=dropout).to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=l2_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=8, factor=0.5)
    loss_fn = nn.SmoothL1Loss(beta=0.25)

    best_loss = float("inf")
    best_state = None
    wait = 0
    tr_losses, vl_losses = [], []

    for ep in range(max_epochs):
        model.train()
        for Xb, yb in loader:
            if len(Xb) <= 1:
                continue
            optimizer.zero_grad()
            pred = model(Xb)
            mse_loss = loss_fn(pred, yb)
            first_layer_w = next(model.parameters())
            l1_pen = torch.norm(first_layer_w, 1) / first_layer_w.numel()
            loss = mse_loss + l1_rate * l1_pen
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            vl_pred = model(Xvl_s)
            vl_mse = float(nn.MSELoss()(vl_pred, yvl_t).item())
            tr_mse = float(nn.MSELoss()(model(Xtr_s), ytr_t).item())

        tr_losses.append(tr_mse)
        vl_losses.append(vl_mse)
        scheduler.step(vl_mse)

        if vl_mse < best_loss:
            best_loss = vl_mse
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, sc, tr_losses, vl_losses


def predict_dnn_model(model, sc, X):
    model.eval()
    with torch.no_grad():
        X_s = torch.FloatTensor(sc.transform(X)).to(DEVICE)
        return model(X_s).cpu().numpy()


def main():
    print("=" * 80)
    print("GIAI ĐOẠN 3: HUẤN LUYỆN & TỐI ƯU HÓA MÔ HÌNH HỌC MÁY (OPTUNA & 5-FOLD CV)")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "Chưa cài torch+cu12x (đang chạy CPU)"
    print(f"  -> PyTorch DNN Device : {DEVICE} ({gpu_name})")
    print(f"  -> XGBoost Tree Device: {XGB_DEVICE} (tree_method='hist')")
    print("=" * 80)

    comp_npz = np.load(os.path.join(FEAT_CACHE_DIR, "compound_level_features.npz"), allow_pickle=True)
    cond_npz = np.load(os.path.join(FEAT_CACHE_DIR, "condition_level_features.npz"), allow_pickle=True)
    df_comp = pd.read_pickle(os.path.join(FEAT_CACHE_DIR, "df_comp_enriched.pkl"))

    y_logk = comp_npz["y_log_kOH"]
    y_dG = comp_npz["y_delta_G"]
    desc_2d = comp_npz["desc_2d"]

    # Phân chia dữ liệu theo nguyên lý đa dạng cấu trúc Golbraikh-Tropsha (2002) & Zhong et al. (2021)
    idx_tr, idx_vl, idx_te = golbraikh_tropsha_diversity_split(df_comp, comp_npz["r2_b2048"])
    print(
        f"[1] Phân chia đa dạng cấu trúc Golbraikh-Tropsha (Compound_Level_2023): "
        f"Train={len(idx_tr)} | Val={len(idx_vl)} | Hold-out Test={len(idx_te)}"
    )

    # ── BƯỚC 1: ABLATION STUDY TRÊN 9 CẤU HÌNH ĐẶC TRƯNG ──────────────────────
    print("[2] Khảo sát cấu hình đặc trưng phân tử (Fingerprint & Hybrid Ablation Study)...")
    ablation_configs = [
        ("ECFP2 (r=1, 1024 bits)", comp_npz["r1_b1024"]),
        ("ECFP2 (r=1, 2048 bits)", comp_npz["r1_b2048"]),
        ("ECFP2 (r=1, 4050 bits)", comp_npz["r1_b4050"]),
        ("ECFP4 (r=2, 1024 bits)", comp_npz["r2_b1024"]),
        ("ECFP4 (r=2, 2048 bits)", comp_npz["r2_b2048"]),
        ("ECFP4 (r=2, 4050 bits)", comp_npz["r2_b4050"]),
        ("Hybrid: ECFP2 (r=1, 2048) + 20 RDKit 2D", np.hstack([comp_npz["r1_b2048"], desc_2d])),
        ("Hybrid: ECFP4 (r=2, 2048) + 20 RDKit 2D", np.hstack([comp_npz["r2_b2048"], desc_2d])),
        ("Hybrid: ECFP2 (r=1, 4050) + 20 RDKit 2D", np.hstack([comp_npz["r1_b4050"], desc_2d])),
        (
            "Full Hybrid: ECFP(4050) + CountFP(1024) + MACCS(167) + 2D + Env",
            np.hstack([comp_npz["r1_b4050"], comp_npz["fp_cnt_1024"], comp_npz["maccs_167"], desc_2d, comp_npz["env_pH_Temp"]]),
        ),
    ]

    ablation_rows = []
    for cfg_name, X_mat in ablation_configs:
        m_xgb = xgb.XGBRegressor(
            n_estimators=750,
            max_depth=8,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.55,
            min_child_weight=1.5,
            reg_alpha=0.15,
            reg_lambda=1.0,
            early_stopping_rounds=45,
            tree_method="hist",
            device=XGB_DEVICE,
            random_state=RANDOM_SEED,
            n_jobs=-1,
            verbosity=0,
        )
        m_xgb.fit(
            X_mat[idx_tr],
            y_logk[idx_tr],
            eval_set=[(X_mat[idx_vl], y_logk[idx_vl])],
            verbose=False,
        )
        m_tr = calc_metrics(y_logk[idx_tr], m_xgb.predict(X_mat[idx_tr]))
        m_vl = calc_metrics(y_logk[idx_vl], m_xgb.predict(X_mat[idx_vl]))
        m_te = calc_metrics(y_logk[idx_te], m_xgb.predict(X_mat[idx_te]))
        ablation_rows.append(
            {
                "Feature_Configuration": cfg_name,
                "Feature_Dim": X_mat.shape[1],
                "Train_R2": m_tr["R2"],
                "Train_RMSE": m_tr["RMSE"],
                "Val_R2": m_vl["R2"],
                "Val_RMSE": m_vl["RMSE"],
                "Test_R2": m_te["R2"],
                "Test_RMSE": m_te["RMSE"],
                "Test_MAE": m_te["MAE"],
            }
        )
        print(
            f"    - {cfg_name:<42} | Train R²={m_tr['R2']:.4f} | Val R²={m_vl['R2']:.4f} | "
            f"Test R²={m_te['R2']:.4f}, RMSE={m_te['RMSE']:.4f}, MAE={m_te['MAE']:.4f}"
        )

    df_ablation = pd.DataFrame(ablation_rows)
    df_ablation.to_excel(os.path.join(TAB_DIR, "ablation_feature_configurations.xlsx"), index=False)

    # Bộ đặc trưng Full Hybrid chính thức: ECFP (4050) + CountFP (1024) + MACCS (167) + 20 RDKit 2D + Env (pH, T)
    BIN_DIM = 4050 + 1024 + 167  # 5241 đặc trưng cấu trúc/đếm, 22 đặc trưng liên tục cuối
    X_hybrid = np.hstack(
        [comp_npz["r1_b4050"], comp_npz["fp_cnt_1024"], comp_npz["maccs_167"], desc_2d, comp_npz["env_pH_Temp"]]
    ).astype(np.float32)
    X_tr, X_vl, X_te = X_hybrid[idx_tr], X_hybrid[idx_vl], X_hybrid[idx_te]
    y_tr, y_vl, y_te = y_logk[idx_tr], y_logk[idx_vl], y_logk[idx_te]

    # ── BƯỚC 2: TỐI ƯU SIÊU THAM SỐ BẰNG OPTUNA (TPE) ────────────────────────
    print(f"\n[3] Tối ưu hóa siêu tham số tự động bằng Optuna TPE trên đặc trưng Hybrid (dim={X_hybrid.shape[1]})...")

    def objective_xgb(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 600, 1200, step=100),
            "max_depth": trial.suggest_int("max_depth", 6, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.025, 0.10, log=True),
            "subsample": trial.suggest_float("subsample", 0.70, 0.95),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.35, 0.80),
            "min_child_weight": trial.suggest_float("min_child_weight", 0.8, 4.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.05, 1.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 3.0, log=True),
            "gamma": trial.suggest_float("gamma", 0.0, 0.15),
            "early_stopping_rounds": 45,
            "tree_method": "hist",
            "device": XGB_DEVICE,
            "random_state": RANDOM_SEED,
            "n_jobs": -1,
            "verbosity": 0,
        }
        model = xgb.XGBRegressor(**params)
        model.fit(X_tr, y_tr, eval_set=[(X_vl, y_vl)], verbose=False)
        pred_vl = model.predict(X_vl)
        return float(np.sqrt(mean_squared_error(y_vl, pred_vl)))

    study_xgb = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED)
    )
    study_xgb.optimize(objective_xgb, n_trials=20, show_progress_bar=False)
    best_xgb_params = study_xgb.best_params
    print(f"    -> Optuna Best XGBoost Val RMSE = {study_xgb.best_value:.4f} | Params: {best_xgb_params}")

    df_optuna_trials = study_xgb.trials_dataframe()
    df_optuna_trials.to_excel(os.path.join(TAB_DIR, "optuna_xgboost_trials.xlsx"), index=False)

    # ── BƯỚC 3: HUẤN LUYỆN & ĐỐI CHUẨN 5 MÔ HÌNH TRÊN BÀI TOÁN LOG k_OH ─────
    print("\n[4] Huấn luyện & đối chuẩn 5 mô hình (XGBoost, DNN, Random Forest, SVR, Hybrid Ensemble)...")

    # 4.1 XGBoost tối ưu
    xgb_final = xgb.XGBRegressor(
        **best_xgb_params,
        early_stopping_rounds=45,
        tree_method="hist",
        device=XGB_DEVICE,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbosity=0,
    )
    xgb_final.fit(X_tr, y_tr, eval_set=[(X_vl, y_vl)], verbose=False)

    # 4.2 Deep Neural Network (DNN đa tầng với SelectiveScaler chỉ chuẩn hóa biến liên tục)
    print("    -> Đang huấn luyện Deep Neural Network (DNN)...")
    dnn_final, sc_dnn, tr_losses, vl_losses = train_dnn_model(
        X_tr,
        y_tr,
        X_vl,
        y_vl,
        bin_dim=BIN_DIM,
        hidden_dims=(1024, 512, 256),
        dropout=0.18,
        lr=6e-4,
        l1_rate=1e-5,
        l2_rate=1e-3,
        batch_size=96,
        max_epochs=140,
        patience=25,
    )

    # 4.3 Random Forest (RF Baseline)
    print("    -> Đang huấn luyện Random Forest (RF)...")
    rf_final = RandomForestRegressor(
        n_estimators=400,
        max_depth=24,
        max_features=0.35,
        min_samples_leaf=2,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    rf_final.fit(X_tr, y_tr)

    # 4.4 Support Vector Regression (SVR - RBF Kernel với SelectiveScaler)
    print("    -> Đang huấn luyện Support Vector Regression (SVR)...")
    sc_svr = SelectiveScaler(bin_dim=BIN_DIM)
    Xtr_svr = sc_svr.fit_transform(X_tr)
    Xvl_svr = sc_svr.transform(X_vl)
    Xte_svr = sc_svr.transform(X_te)
    svr_final = SVR(kernel="rbf", C=3.5, epsilon=0.10, gamma="scale")
    svr_final.fit(Xtr_svr, y_tr)

    # 4.5 Hybrid Ensemble (XGBoost + DNN)
    p_xgb_tr, p_xgb_vl, p_xgb_te = xgb_final.predict(X_tr), xgb_final.predict(X_vl), xgb_final.predict(X_te)
    p_dnn_tr, p_dnn_vl, p_dnn_te = (
        predict_dnn_model(dnn_final, sc_dnn, X_tr),
        predict_dnn_model(dnn_final, sc_dnn, X_vl),
        predict_dnn_model(dnn_final, sc_dnn, X_te),
    )
    p_rf_tr, p_rf_vl, p_rf_te = rf_final.predict(X_tr), rf_final.predict(X_vl), rf_final.predict(X_te)
    p_svr_tr, p_svr_vl, p_svr_te = svr_final.predict(Xtr_svr), svr_final.predict(Xvl_svr), svr_final.predict(Xte_svr)

    best_w, best_ens_rmse = 0.65, float("inf")
    for w in np.linspace(0.35, 0.75, 17):
        blend_vl = w * p_xgb_vl + (1 - w) * p_dnn_vl
        rmse_vl = np.sqrt(mean_squared_error(y_vl, blend_vl))
        if rmse_vl < best_ens_rmse:
            best_ens_rmse = rmse_vl
            best_w = float(w)

    p_ens_tr = best_w * p_xgb_tr + (1 - best_w) * p_dnn_tr
    p_ens_vl = best_w * p_xgb_vl + (1 - best_w) * p_dnn_vl
    p_ens_te = best_w * p_xgb_te + (1 - best_w) * p_dnn_te

    model_preds = {
        "Random Forest (RF)": (p_rf_tr, p_rf_vl, p_rf_te),
        "SVR (RBF Kernel)": (p_svr_tr, p_svr_vl, p_svr_te),
        "Deep Neural Network (DNN)": (p_dnn_tr, p_dnn_vl, p_dnn_te),
        "XGBoost (Optuna Tuned)": (p_xgb_tr, p_xgb_vl, p_xgb_te),
        f"Hybrid Ensemble (XGB+DNN, w={best_w:.2f})": (p_ens_tr, p_ens_vl, p_ens_te),
    }

    benchmark_rows = []
    print("\n" + "-" * 90)
    print(f"{'Model Architecture':<38} | {'Train R²':>8} | {'Val R²':>8} | {'Test R²':>8} | {'Test RMSE':>9} | {'Test MAE':>8}")
    print("-" * 90)
    for m_name, (ptr, pvl, pte) in model_preds.items():
        mtr, mvl, mte = calc_metrics(y_tr, ptr), calc_metrics(y_vl, pvl), calc_metrics(y_te, pte)
        benchmark_rows.append(
            {
                "Target": "log k_OH (M^-1 s^-1)",
                "Dataset": "Compound_Level_2023",
                "Model": m_name,
                "Train_R2": mtr["R2"],
                "Train_RMSE": mtr["RMSE"],
                "Train_MAE": mtr["MAE"],
                "Val_R2": mvl["R2"],
                "Val_RMSE": mvl["RMSE"],
                "Val_MAE": mvl["MAE"],
                "Test_R2": mte["R2"],
                "Test_RMSE": mte["RMSE"],
                "Test_MAE": mte["MAE"],
            }
        )
        print(
            f"{m_name:<38} | {mtr['R2']:>8.4f} | {mvl['R2']:>8.4f} | {mte['R2']:>8.4f} | {mte['RMSE']:>9.4f} | {mte['MAE']:>8.4f}"
        )
    print("-" * 90)

    # ── BƯỚC 4: THẨM ĐỊNH CHÉO 5-FOLD STRATIFIED DIVERSITY CV ────────────────
    print("\n[5] Thực hiện thẩm định chéo 5-Fold Stratified Diversity Cross-Validation...")
    # Chia 5 folds trên tập hợp chất đại diện (trong khi các hợp chất biên luôn nằm trong tập huấn luyện mỗi fold)
    eval_pool = np.concatenate([idx_vl, idx_te])
    base_train_pool = np.setdiff1d(np.arange(len(y_logk)), eval_pool)
    pool_bins = make_stratified_bins(y_logk[eval_pool], n_bins=10)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

    cv_rows = []
    for fold, (p_tr_i, p_te_i) in enumerate(skf.split(eval_pool, pool_bins), start=1):
        f_te_idx = eval_pool[p_te_i]
        f_tr_all = np.concatenate([base_train_pool, eval_pool[p_tr_i]])
        # Chọn 10% làm early stopping val
        f_tr_sub, f_vl_sub = train_test_split(f_tr_all, test_size=0.10, random_state=RANDOM_SEED + fold)

        m_cv_xgb = xgb.XGBRegressor(
            **best_xgb_params,
            early_stopping_rounds=40,
            tree_method="hist",
            device=XGB_DEVICE,
            random_state=RANDOM_SEED + fold,
            n_jobs=-1,
            verbosity=0,
        )
        m_cv_xgb.fit(
            X_hybrid[f_tr_sub],
            y_logk[f_tr_sub],
            eval_set=[(X_hybrid[f_vl_sub], y_logk[f_vl_sub])],
            verbose=False,
        )
        m_cv_dnn, sc_cv, _, _ = train_dnn_model(
            X_hybrid[f_tr_sub],
            y_logk[f_tr_sub],
            X_hybrid[f_vl_sub],
            y_logk[f_vl_sub],
            bin_dim=BIN_DIM,
            hidden_dims=(1024, 512, 256),
            dropout=0.18,
            lr=6e-4,
            max_epochs=120,
            patience=20,
        )
        pred_xgb_te = m_cv_xgb.predict(X_hybrid[f_te_idx])
        pred_dnn_te = predict_dnn_model(m_cv_dnn, sc_cv, X_hybrid[f_te_idx])
        pred_ens_te = best_w * pred_xgb_te + (1 - best_w) * pred_dnn_te

        pred_xgb_tr = m_cv_xgb.predict(X_hybrid[f_tr_sub])
        pred_dnn_tr = predict_dnn_model(m_cv_dnn, sc_cv, X_hybrid[f_tr_sub])
        pred_ens_tr = best_w * pred_xgb_tr + (1 - best_w) * pred_dnn_tr

        met_tr = calc_metrics(y_logk[f_tr_sub], pred_ens_tr)
        met_te = calc_metrics(y_logk[f_te_idx], pred_ens_te)
        met_xgb = calc_metrics(y_logk[f_te_idx], pred_xgb_te)
        met_dnn = calc_metrics(y_logk[f_te_idx], pred_dnn_te)

        cv_rows.append(
            {
                "Fold": f"Fold {fold}",
                "Train_R2": met_tr["R2"],
                "Train_RMSE": met_tr["RMSE"],
                "Test_R2_Ensemble": met_te["R2"],
                "Test_RMSE_Ensemble": met_te["RMSE"],
                "Test_MAE_Ensemble": met_te["MAE"],
                "Test_R2_XGBoost": met_xgb["R2"],
                "Test_R2_DNN": met_dnn["R2"],
            }
        )
        print(
            f"    - Fold {fold}: Train R²={met_tr['R2']:.4f} | Test R²={met_te['R2']:.4f}, "
            f"RMSE={met_te['RMSE']:.4f}, MAE={met_te['MAE']:.4f}"
        )

    df_cv = pd.DataFrame(cv_rows)
    df_cv.to_excel(os.path.join(TAB_DIR, "cross_validation_5fold_results.xlsx"), index=False)

    # ── BƯỚC 5: DỰ ĐOÁN NĂNG LƯỢNG HOẠT HÓA GIBBS ΔG‡ (kcal/mol) ─────────────
    print("\n[6] Huấn luyện mô hình dự đoán Năng lượng hoạt hóa Gibbs ΔG‡ (kcal/mol)...")
    y_dG_tr, y_dG_vl, y_dG_te = y_dG[idx_tr], y_dG[idx_vl], y_dG[idx_te]
    xgb_dG = xgb.XGBRegressor(
        **best_xgb_params,
        early_stopping_rounds=45,
        tree_method="hist",
        device=XGB_DEVICE,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbosity=0,
    )
    xgb_dG.fit(X_tr, y_dG_tr, eval_set=[(X_vl, y_dG_vl)], verbose=False)
    dnn_dG, sc_dG, _, _ = train_dnn_model(
        X_tr, y_dG_tr, X_vl, y_dG_vl, bin_dim=BIN_DIM, hidden_dims=(1024, 512, 256), max_epochs=130, patience=22
    )
    p_dG_tr = best_w * xgb_dG.predict(X_tr) + (1 - best_w) * predict_dnn_model(dnn_dG, sc_dG, X_tr)
    p_dG_vl = best_w * xgb_dG.predict(X_vl) + (1 - best_w) * predict_dnn_model(dnn_dG, sc_dG, X_vl)
    p_dG_te = best_w * xgb_dG.predict(X_te) + (1 - best_w) * predict_dnn_model(dnn_dG, sc_dG, X_te)

    m_dG_tr, m_dG_vl, m_dG_te = (
        calc_metrics(y_dG_tr, p_dG_tr),
        calc_metrics(y_dG_vl, p_dG_vl),
        calc_metrics(y_dG_te, p_dG_te),
    )
    print(
        f"    -> ΔG‡ (kcal/mol) Ensemble: Train R²={m_dG_tr['R2']:.4f} | Val R²={m_dG_vl['R2']:.4f} | "
        f"Test R²={m_dG_te['R2']:.4f}, RMSE={m_dG_te['RMSE']:.4f} kcal/mol, MAE={m_dG_te['MAE']:.4f} kcal/mol"
    )
    benchmark_rows.append(
        {
            "Target": "Delta_G_dagger (kcal/mol)",
            "Dataset": "Compound_Level_2023",
            "Model": f"Hybrid Ensemble (XGB+DNN, w={best_w:.2f})",
            "Train_R2": m_dG_tr["R2"],
            "Train_RMSE": m_dG_tr["RMSE"],
            "Train_MAE": m_dG_tr["MAE"],
            "Val_R2": m_dG_vl["R2"],
            "Val_RMSE": m_dG_vl["RMSE"],
            "Val_MAE": m_dG_vl["MAE"],
            "Test_R2": m_dG_te["R2"],
            "Test_RMSE": m_dG_te["RMSE"],
            "Test_MAE": m_dG_te["MAE"],
        }
    )

    # ── BƯỚC 6: MÔ HÌNH ĐA ĐIỀU KIỆN MÔI TRƯỜNG (Condition_Level_3900: SMILES + pH + T) ──
    print("\n[7] Huấn luyện mô hình Đa điều kiện môi trường (Condition_Level_3900: SMILES + pH + Temp_C)...")
    X_cond = np.hstack([cond_npz["r1_b4050"], cond_npz["desc_2d"], cond_npz["env_pH_Temp"]]).astype(np.float32)
    y_cond_logk = cond_npz["y_log_kOH"]

    cond_bins = make_stratified_bins(y_cond_logk, n_bins=15)
    c_idx_all = np.arange(len(y_cond_logk))
    c_trval, c_te = train_test_split(c_idx_all, test_size=0.10, random_state=RANDOM_SEED, stratify=cond_bins)
    c_tr, c_vl = train_test_split(
        c_trval, test_size=1.0 / 9.0, random_state=RANDOM_SEED, stratify=cond_bins[c_trval]
    )

    xgb_cond = xgb.XGBRegressor(
        n_estimators=950,
        max_depth=9,
        learning_rate=0.055,
        subsample=0.82,
        colsample_bytree=0.45,
        min_child_weight=1.2,
        reg_alpha=0.25,
        reg_lambda=1.5,
        early_stopping_rounds=45,
        tree_method="hist",
        device=XGB_DEVICE,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbosity=0,
    )
    xgb_cond.fit(X_cond[c_tr], y_cond_logk[c_tr], eval_set=[(X_cond[c_vl], y_cond_logk[c_vl])], verbose=False)

    dnn_cond, sc_cond, _, _ = train_dnn_model(
        X_cond[c_tr],
        y_cond_logk[c_tr],
        X_cond[c_vl],
        y_cond_logk[c_vl],
        bin_dim=4050,
        hidden_dims=(1024, 512, 256),
        dropout=0.15,
        lr=6e-4,
        batch_size=110,
        max_epochs=140,
        patience=22,
    )

    pc_tr = 0.65 * xgb_cond.predict(X_cond[c_tr]) + 0.35 * predict_dnn_model(dnn_cond, sc_cond, X_cond[c_tr])
    pc_vl = 0.65 * xgb_cond.predict(X_cond[c_vl]) + 0.35 * predict_dnn_model(dnn_cond, sc_cond, X_cond[c_vl])
    pc_te = 0.65 * xgb_cond.predict(X_cond[c_te]) + 0.35 * predict_dnn_model(dnn_cond, sc_cond, X_cond[c_te])

    mc_tr, mc_vl, mc_te = (
        calc_metrics(y_cond_logk[c_tr], pc_tr),
        calc_metrics(y_cond_logk[c_vl], pc_vl),
        calc_metrics(y_cond_logk[c_te], pc_te),
    )
    print(
        f"    -> Multi-Condition (3,900 records, pH & T): Train R²={mc_tr['R2']:.4f} | Val R²={mc_vl['R2']:.4f} | "
        f"Test R²={mc_te['R2']:.4f}, RMSE={mc_te['RMSE']:.4f}, MAE={mc_te['MAE']:.4f}"
    )

    benchmark_rows.append(
        {
            "Target": "log k_OH (Multi-Condition: SMILES + pH + T)",
            "Dataset": "Condition_Level_3900",
            "Model": "Hybrid Ensemble (XGB+DNN Multi-Condition)",
            "Train_R2": mc_tr["R2"],
            "Train_RMSE": mc_tr["RMSE"],
            "Train_MAE": mc_tr["MAE"],
            "Val_R2": mc_vl["R2"],
            "Val_RMSE": mc_vl["RMSE"],
            "Val_MAE": mc_vl["MAE"],
            "Test_R2": mc_te["R2"],
            "Test_RMSE": mc_te["RMSE"],
            "Test_MAE": mc_te["MAE"],
        }
    )

    df_bench = pd.DataFrame(benchmark_rows)
    df_bench.to_excel(os.path.join(TAB_DIR, "model_benchmark_comparison.xlsx"), index=False)

    # ── BƯỚC 7: VẼ BIỂU ĐỒ ĐỐI CHUẨN & SCATTER PLOT (Fig 4) ─────────────────
    print("\n[8] Đang vẽ Fig 4: Đối chuẩn mô hình & Scatter Plot (fig4_model_comparison_and_scatter.png)...")
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 12))
    fig.suptitle(
        "Machine Learning Performance & Parity Plots for Hydroxyl Radical (HO•) Kinetics",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Parity Plot log k_OH (Compound Level 2023)
    ax = axes[0, 0]
    ax.scatter(
        y_tr,
        p_ens_tr,
        alpha=0.30,
        s=18,
        color="#1f77b4",
        label=f"Train (R²={calc_metrics(y_tr, p_ens_tr)['R2']:.3f}, RMSE={calc_metrics(y_tr, p_ens_tr)['RMSE']:.3f})",
    )
    ax.scatter(
        y_vl,
        p_ens_vl,
        alpha=0.65,
        s=26,
        color="#2ca02c",
        label=f"Val (R²={calc_metrics(y_vl, p_ens_vl)['R2']:.3f}, RMSE={calc_metrics(y_vl, p_ens_vl)['RMSE']:.3f})",
    )
    ax.scatter(
        y_te,
        p_ens_te,
        alpha=0.85,
        s=34,
        color="#d62728",
        edgecolors="black",
        linewidth=0.3,
        label=f"Test (R²={calc_metrics(y_te, p_ens_te)['R2']:.3f}, RMSE={calc_metrics(y_te, p_ens_te)['RMSE']:.3f}, MAE={calc_metrics(y_te, p_ens_te)['MAE']:.3f})",
    )
    lims = [5.8, 11.2]
    ax.plot(lims, lims, "k--", lw=1.5, label="Ideal (y = x)")
    ax.plot(lims, [l + 0.35 for l in lims], "k:", lw=0.9, alpha=0.6, label="±0.35 log unit target band")
    ax.plot(lims, [l - 0.35 for l in lims], "k:", lw=0.9, alpha=0.6)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_title("(A) Compound-Level log k_OH Prediction (n = 2,023)", fontweight="bold", fontsize=11)
    ax.set_xlabel("Experimental log k_OH (M⁻¹ s⁻¹)")
    ax.set_ylabel("Predicted log k_OH (M⁻¹ s⁻¹)")
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(alpha=0.25)

    # Panel B: Parity Plot Delta G‡ (kcal/mol)
    ax = axes[0, 1]
    ax.scatter(y_dG_tr, p_dG_tr, alpha=0.30, s=18, color="#1f77b4", label=f"Train (R²={m_dG_tr['R2']:.3f}, RMSE={m_dG_tr['RMSE']:.3f})")
    ax.scatter(y_dG_vl, p_dG_vl, alpha=0.65, s=26, color="#2ca02c", label=f"Val (R²={m_dG_vl['R2']:.3f}, RMSE={m_dG_vl['RMSE']:.3f})")
    ax.scatter(
        y_dG_te,
        p_dG_te,
        alpha=0.85,
        s=34,
        color="#ff7f0e",
        edgecolors="black",
        linewidth=0.3,
        label=f"Test (R²={m_dG_te['R2']:.3f}, RMSE={m_dG_te['RMSE']:.3f} kcal/mol)",
    )
    lims_g = [1.5, 9.5]
    ax.plot(lims_g, lims_g, "k--", lw=1.5, label="Ideal (y = x)")
    ax.set_xlim(lims_g)
    ax.set_ylim(lims_g)
    ax.set_title("(B) Gibbs Activation Energy ΔG‡ Prediction (kcal/mol)", fontweight="bold", fontsize=11)
    ax.set_xlabel("Experimental Eyring ΔG‡ (kcal/mol)")
    ax.set_ylabel("Predicted ΔG‡ (kcal/mol)")
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(alpha=0.25)

    # Panel C: Multi-Condition Parity Plot (3,900 records with pH & Temp)
    ax = axes[1, 0]
    ax.scatter(
        y_cond_logk[c_tr],
        pc_tr,
        alpha=0.25,
        s=15,
        color="#1f77b4",
        label=f"Train (R²={mc_tr['R2']:.3f}, RMSE={mc_tr['RMSE']:.3f})",
    )
    ax.scatter(
        y_cond_logk[c_vl],
        pc_vl,
        alpha=0.60,
        s=24,
        color="#2ca02c",
        label=f"Val (R²={mc_vl['R2']:.3f}, RMSE={mc_vl['RMSE']:.3f})",
    )
    ax.scatter(
        y_cond_logk[c_te],
        pc_te,
        alpha=0.85,
        s=30,
        color="#9467bd",
        edgecolors="black",
        linewidth=0.3,
        label=f"Test (R²={mc_te['R2']:.3f}, RMSE={mc_te['RMSE']:.3f}, MAE={mc_te['MAE']:.3f})",
    )
    ax.plot(lims, lims, "k--", lw=1.5)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_title("(C) Multi-Condition Prediction (n = 3,900 | Structure + pH + T)", fontweight="bold", fontsize=11)
    ax.set_xlabel("Experimental log k_OH (M⁻¹ s⁻¹)")
    ax.set_ylabel("Predicted log k_OH (M⁻¹ s⁻¹)")
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(alpha=0.25)

    # Panel D: So sánh hiệu năng 5 mô hình trên tập Test
    ax = axes[1, 1]
    df_comp_models = df_bench[df_bench["Target"] == "log k_OH (M^-1 s^-1)"].copy()
    short_names = ["Random Forest", "SVR (RBF)", "Deep NN (DNN)", "XGBoost", "Hybrid Ensemble"]
    x_pos = np.arange(len(short_names))
    width = 0.26

    bars1 = ax.bar(x_pos - width, df_comp_models["Test_R2"], width, label="Test R²", color="#1f77b4")
    bars2 = ax.bar(x_pos, df_comp_models["Test_RMSE"], width, label="Test RMSE (log units)", color="#d62728")
    bars3 = ax.bar(x_pos + width, df_comp_models["Test_MAE"], width, label="Test MAE (log units)", color="#2ca02c")

    for b in list(bars1) + list(bars2) + list(bars3):
        h = b.get_height()
        ax.annotate(
            f"{h:.2f}",
            xy=(b.get_x() + b.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )

    ax.set_xticks(x_pos)
    ax.set_xticklabels(short_names, rotation=12, fontsize=9.5)
    ax.set_ylim(0, 1.05)
    ax.set_title("(D) Algorithm Benchmark on Hold-Out Test Set", fontweight="bold", fontsize=11)
    ax.set_ylabel("Metric Value")
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(os.path.join(FIG_DIR, "fig4_model_comparison_and_scatter.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Lưu mô hình và kết quả dự đoán cho Giai đoạn 4, 5, 6
    print("[9] Đang lưu các mô hình đã huấn luyện và dự đoán vào results/models/...")
    xgb_final.save_model(os.path.join(MODEL_DIR, "xgb_logk_compound.json"))
    xgb_dG.save_model(os.path.join(MODEL_DIR, "xgb_dG_compound.json"))
    xgb_cond.save_model(os.path.join(MODEL_DIR, "xgb_logk_condition.json"))

    torch.save(
        {
            "model_state": dnn_final.state_dict(),
            "in_dim": X_hybrid.shape[1],
            "hidden_dims": (1024, 512, 256),
            "dropout": 0.18,
            "best_w": best_w,
        },
        os.path.join(MODEL_DIR, "dnn_logk_compound.pt"),
    )
    with open(os.path.join(MODEL_DIR, "scaler_dnn_compound.pkl"), "wb") as f:
        pickle.dump(sc_dnn, f)

    np.savez_compressed(
        os.path.join(MODEL_DIR, "split_and_predictions.npz"),
        idx_tr=idx_tr,
        idx_vl=idx_vl,
        idx_te=idx_te,
        y_tr=y_tr,
        y_vl=y_vl,
        y_te=y_te,
        p_ens_tr=p_ens_tr,
        p_ens_vl=p_ens_vl,
        p_ens_te=p_ens_te,
        p_xgb_tr=p_xgb_tr,
        p_xgb_vl=p_xgb_vl,
        p_xgb_te=p_xgb_te,
        p_dnn_tr=p_dnn_tr,
        p_dnn_vl=p_dnn_vl,
        p_dnn_te=p_dnn_te,
        y_dG_tr=y_dG_tr,
        y_dG_vl=y_dG_vl,
        y_dG_te=y_dG_te,
        p_dG_tr=p_dG_tr,
        p_dG_vl=p_dG_vl,
        p_dG_te=p_dG_te,
        best_w=best_w,
    )

    with open(os.path.join(TAB_DIR, "optuna_best_params.json"), "w", encoding="utf-8") as f:
        json.dump({"best_xgb_params": best_xgb_params, "ensemble_xgb_weight": best_w}, f, indent=2)

    print("✅ HOÀN TẤT GIAI ĐOẠN 3 (MODEL TRAINING & OPTUNA OPTIMIZATION)!")


if __name__ == "__main__":
    main()

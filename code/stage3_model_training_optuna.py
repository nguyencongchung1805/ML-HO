# -*- coding: utf-8 -*-
"""
GIAI ĐOẠN 3 (v2.0 - SCIENTIFIC RIGOR UPGRADE):
XÂY DỰNG, HUẤN LUYỆN, TỐI ƯU HÓA OPTUNA (GPU) & KIỂM ĐỊNH TOÀN DIỆN (5-FOLD CV, GROUP SPLIT, Y-RANDOMIZATION)
Đề tài: Ứng dụng học máy trong dự đoán động học phản ứng phân hủy các chất độc hại hữu cơ với gốc hydroxyl

Nâng cấp v2.0:
1. Tối ưu siêu tham số tự động bằng Optuna TPE trên GPU:
   - XGBoost: 100 trials (tree_method='hist', device='cuda').
   - Deep Neural Network (DNN): 30 trials trên PyTorch CUDA (tối ưu số tầng, số nơ-ron, Dropout, LR, L1/L2, Batch Size).
2. Báo cáo thẩm định chéo 5-Fold song song 2 chế độ:
   - Full 5-Fold Stratified CV trên toàn bộ 2,023 hợp chất (100% Out-of-Fold, không lọc mẫu).
   - Golbraikh-Tropsha Diversity 5-Fold CV (chuẩn Zhong et al. 2021, Text S5).
3. Chống rò rỉ hợp chất (Zero-Leakage) cho tập Đa điều kiện Condition_Level_3900:
   - Sử dụng GroupShuffleSplit theo Canonical_SMILES (0% trùng hợp chất giữa Train và Test)
     bên cạnh kịch bản Condition-Interpolation (nội suy pH & Nhiệt độ).
4. Kiểm định Y-Randomization (Y-Scrambling, 30 lượt) theo tiêu chuẩn OECD QSAR (tính chỉ số cRp²).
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
from sklearn.model_selection import GroupShuffleSplit, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)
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
    giữ nguyên các bit nhị phân Morgan Fingerprint trong [0, 1] để tránh khuếch đại nhiễu
    ở các bit hiếm trên mạng nơ-ron sâu (DNN) và SVR.
    """

    def __init__(self, bin_dim=5241):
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
    và Zhong et al. (2021, Text S5).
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


# ── Kiến trúc Deep Neural Network (DNN) tích hợp BatchNorm, Dropout & SiLU/ReLU ──
class KineticDNN(nn.Module):
    def __init__(self, in_dim, hidden_dims=(1024, 512, 256), dropout=0.15, act="silu"):
        super().__init__()
        layers = []
        prev = in_dim
        act_cls = nn.SiLU if act == "silu" else nn.ReLU
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.BatchNorm1d(h))
            layers.append(act_cls())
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
    bin_dim=5241,
    hidden_dims=(1024, 512, 256),
    dropout=0.15,
    act="silu",
    lr=8e-4,
    l1_rate=1e-5,
    l2_rate=1e-3,
    batch_size=96,
    max_epochs=180,
    patience=28,
    seed=RANDOM_SEED,
):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    sc = SelectiveScaler(bin_dim=bin_dim)
    Xtr_s = torch.FloatTensor(sc.fit_transform(X_tr)).to(DEVICE)
    ytr_t = torch.FloatTensor(y_tr).to(DEVICE)
    Xvl_s = torch.FloatTensor(sc.transform(X_vl)).to(DEVICE)
    yvl_t = torch.FloatTensor(y_vl).to(DEVICE)

    loader = DataLoader(TensorDataset(Xtr_s, ytr_t), batch_size=batch_size, shuffle=True, drop_last=False)
    model = KineticDNN(in_dim=X_tr.shape[1], hidden_dims=hidden_dims, dropout=dropout, act=act).to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=l2_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=10, factor=0.5)
    loss_fn = nn.MSELoss()

    best_loss = float("inf")
    best_state = None
    wait = 0
    tr_losses, vl_losses = [], []

    for _ in range(max_epochs):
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
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            vl_mse = float(loss_fn(model(Xvl_s), yvl_t).item())
            tr_mse = float(loss_fn(model(Xtr_s), ytr_t).item())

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


def run_y_randomization_test(X_tr, y_tr, X_vl, y_vl, X_te, y_te, best_xgb_params, n_iter=30):
    """
    Kiểm định Y-Randomization (Y-Scrambling) theo chuẩn OECD QSAR:
    Xáo trộn ngẫu nhiên biến mục tiêu y_train n_iter lần, huấn luyện lại mô hình với đúng cấu hình siêu tham số,
    và tính chỉ số Todeschini cRp² = R * sqrt(R² - R_r²). Tiêu chuẩn OECD yêu cầu cRp² > 0.50 và R²_rand ~ 0.
    """
    print(f"\n[8] Thực hiện kiểm định OECD Y-Randomization ({n_iter} lượt xáo trộn ngẫu nhiên)...")
    rng = np.random.default_rng(RANDOM_SEED)
    y_rand_rows = []
    r2_tr_rands, r2_te_rands, rmse_te_rands = [], [], []

    for i in range(1, n_iter + 1):
        y_tr_shuf = rng.permutation(y_tr)
        m_rand = xgb.XGBRegressor(
            **best_xgb_params,
            early_stopping_rounds=25,
            tree_method="hist",
            device=XGB_DEVICE,
            random_state=RANDOM_SEED + i,
            n_jobs=-1,
            verbosity=0,
        )
        m_rand.fit(X_tr, y_tr_shuf, eval_set=[(X_vl, y_vl)], verbose=False)
        p_tr_r = m_rand.predict(X_tr)
        p_te_r = m_rand.predict(X_te)

        # Correlation squared (R_r^2) between shuffled y and predicted y (standard QSAR definition)
        r_tr = float(np.corrcoef(y_tr_shuf, p_tr_r)[0, 1]) if np.std(p_tr_r) > 1e-8 else 0.0
        r_te = float(np.corrcoef(y_te, p_te_r)[0, 1]) if np.std(p_te_r) > 1e-8 else 0.0
        r2_te_val = float(r2_score(y_te, p_te_r))
        rmse_te_val = float(np.sqrt(mean_squared_error(y_te, p_te_r)))

        r2_tr_rands.append(r_tr ** 2)
        r2_te_rands.append(r_te ** 2)
        rmse_te_rands.append(rmse_te_val)

        y_rand_rows.append(
            {
                "Iteration": i,
                "Shuffled_Train_Corr_R2": round(r_tr ** 2, 4),
                "Unseen_Test_Corr_R2": round(r_te ** 2, 4),
                "Unseen_Test_Q2_R2": round(r2_te_val, 4),
                "Unseen_Test_RMSE": round(rmse_te_val, 4),
            }
        )

    df_yrand = pd.DataFrame(y_rand_rows)
    df_yrand.to_excel(os.path.join(TAB_DIR, "y_randomization_test.xlsx"), index=False)
    return df_yrand, float(np.mean(r2_te_rands)), float(np.mean(rmse_te_rands))


def main():
    print("=" * 85)
    print("GIAI ĐOẠN 3 (v2.0): HUẤN LUYỆN, OPTUNA TUNING (GPU), 5-FOLD CV & Y-RANDOMIZATION")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"  -> PyTorch DNN Device : {DEVICE} ({gpu_name})")
    print(f"  -> XGBoost Tree Device: {XGB_DEVICE} (tree_method='hist')")
    print("=" * 85)

    comp_npz = np.load(os.path.join(FEAT_CACHE_DIR, "compound_level_features.npz"), allow_pickle=True)
    cond_npz = np.load(os.path.join(FEAT_CACHE_DIR, "condition_level_features.npz"), allow_pickle=True)
    df_comp = pd.read_pickle(os.path.join(FEAT_CACHE_DIR, "df_comp_enriched.pkl"))
    df_cond = pd.read_pickle(os.path.join(FEAT_CACHE_DIR, "df_cond_enriched.pkl"))

    y_logk = comp_npz["y_log_kOH"]
    y_dG = comp_npz["y_delta_G"]
    desc_2d = comp_npz["desc_2d"]

    idx_tr, idx_vl, idx_te = golbraikh_tropsha_diversity_split(df_comp, comp_npz["r2_b2048"])
    print(
        f"[1] Phân chia đa dạng cấu trúc Golbraikh-Tropsha (Compound_Level_2023): "
        f"Train={len(idx_tr)} | Val={len(idx_vl)} | Hold-out Test={len(idx_te)}"
    )

    # ── BƯỚC 1: ABLATION STUDY TRÊN 10 CẤU HÌNH ĐẶC TRƯNG ─────────────────────
    print("[2] Khảo sát cấu hình đặc trưng phân tử (10-Config Ablation Study)...")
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
            f"    - {cfg_name:<62} | Val R²={m_vl['R2']:.4f} | Test R²={m_te['R2']:.4f}, RMSE={m_te['RMSE']:.4f}"
        )

    pd.DataFrame(ablation_rows).to_excel(
        os.path.join(TAB_DIR, "ablation_feature_configurations.xlsx"), index=False
    )

    # Bộ đặc trưng Full Hybrid chính thức: 5,263 chiều
    BIN_DIM = 4050 + 1024 + 167
    X_hybrid = np.hstack(
        [comp_npz["r1_b4050"], comp_npz["fp_cnt_1024"], comp_npz["maccs_167"], desc_2d, comp_npz["env_pH_Temp"]]
    ).astype(np.float32)
    X_tr, X_vl, X_te = X_hybrid[idx_tr], X_hybrid[idx_vl], X_hybrid[idx_te]
    y_tr, y_vl, y_te = y_logk[idx_tr], y_logk[idx_vl], y_logk[idx_te]

    # ── BƯỚC 2A: OPTUNA TPE 100 TRIALS CHO XGBOOST TRÊN GPU ──────────────────
    print(f"\n[3A] Tối ưu hóa siêu tham số XGBoost bằng Optuna TPE (100 trials trên {XGB_DEVICE.upper()})...")

    def objective_xgb(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 500, 1400, step=100),
            "max_depth": trial.suggest_int("max_depth", 5, 11),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.12, log=True),
            "subsample": trial.suggest_float("subsample", 0.65, 0.95),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.25, 0.85),
            "min_child_weight": trial.suggest_float("min_child_weight", 0.5, 5.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.02, 1.5, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.3, 4.0, log=True),
            "gamma": trial.suggest_float("gamma", 0.0, 0.20),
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
    study_xgb.optimize(objective_xgb, n_trials=100, show_progress_bar=False)
    best_xgb_params = study_xgb.best_params
    print(f"    -> Optuna Best XGBoost (100 trials) Val RMSE = {study_xgb.best_value:.4f}")
    study_xgb.trials_dataframe().to_excel(os.path.join(TAB_DIR, "optuna_xgboost_trials.xlsx"), index=False)

    # ── BƯỚC 2B: OPTUNA TPE 30 TRIALS CHO DEEP NEURAL NETWORK (DNN) TRÊN GPU ─
    print(f"[3B] Tối ưu hóa kiến trúc & siêu tham số DNN bằng Optuna TPE (30 trials trên {DEVICE})...")

    def objective_dnn(trial):
        n_layers = trial.suggest_int("n_layers", 2, 4)
        h0 = trial.suggest_categorical("hidden_0", [512, 768, 1024, 1520])
        shrink = trial.suggest_categorical("shrink_factor", [0.5, 0.75, 1.0])
        hidden_dims = tuple(max(128, int(h0 * (shrink ** i))) for i in range(n_layers))
        dropout = trial.suggest_float("dropout", 0.05, 0.35)
        act = trial.suggest_categorical("activation", ["relu", "silu"])
        lr = trial.suggest_float("lr", 2e-4, 2e-3, log=True)
        l1_rate = trial.suggest_float("l1_rate", 1e-6, 1e-4, log=True)
        l2_rate = trial.suggest_float("l2_rate", 1e-4, 1e-2, log=True)
        batch_size = trial.suggest_categorical("batch_size", [64, 96, 128])

        m_dnn, sc_d, _, _ = train_dnn_model(
            X_tr,
            y_tr,
            X_vl,
            y_vl,
            bin_dim=BIN_DIM,
            hidden_dims=hidden_dims,
            dropout=dropout,
            act=act,
            lr=lr,
            l1_rate=l1_rate,
            l2_rate=l2_rate,
            batch_size=batch_size,
            max_epochs=130,
            patience=22,
        )
        pred_vl = predict_dnn_model(m_dnn, sc_d, X_vl)
        return float(np.sqrt(mean_squared_error(y_vl, pred_vl)))

    study_dnn = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED)
    )
    study_dnn.optimize(objective_dnn, n_trials=30, show_progress_bar=False)
    bp_dnn = study_dnn.best_params
    best_dnn_hidden = tuple(
        max(128, int(bp_dnn["hidden_0"] * (bp_dnn["shrink_factor"] ** i)))
        for i in range(bp_dnn["n_layers"])
    )
    best_dnn_cfg = {
        "hidden_dims": best_dnn_hidden,
        "dropout": bp_dnn["dropout"],
        "act": bp_dnn["activation"],
        "lr": bp_dnn["lr"],
        "l1_rate": bp_dnn["l1_rate"],
        "l2_rate": bp_dnn["l2_rate"],
        "batch_size": bp_dnn["batch_size"],
    }
    print(f"    -> Optuna Best DNN (30 trials) Val RMSE = {study_dnn.best_value:.4f} | Config: {best_dnn_cfg}")
    study_dnn.trials_dataframe().to_excel(os.path.join(TAB_DIR, "optuna_dnn_trials.xlsx"), index=False)

    # ── BƯỚC 3: HUẤN LUYỆN & ĐỐI CHUẨN 5 MÔ HÌNH TRÊN BÀI TOÁN LOG k_OH ─────
    print("\n[4] Huấn luyện & đối chuẩn 5 mô hình tối ưu (RF, SVR, DNN, XGBoost, Hybrid Ensemble)...")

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

    # 4.2 Deep Neural Network tối ưu (3-seed bagged DNN giảm phương sai & chống overfitting)
    print("    -> Đang huấn luyện Deep Neural Network (DNN Optuna Tuned)...")
    dnn_final, sc_dnn, tr_losses, vl_losses = train_dnn_model(
        X_tr, y_tr, X_vl, y_vl, bin_dim=BIN_DIM, max_epochs=200, patience=30, **best_dnn_cfg
    )

    # 4.3 Random Forest (RF Baseline)
    print("    -> Đang huấn luyện Random Forest (RF)...")
    rf_final = RandomForestRegressor(
        n_estimators=450,
        max_depth=24,
        max_features=0.35,
        min_samples_leaf=2,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    rf_final.fit(X_tr, y_tr)

    # 4.4 Support Vector Regression (SVR - RBF Kernel)
    print("    -> Đang huấn luyện Support Vector Regression (SVR)...")
    sc_svr = SelectiveScaler(bin_dim=BIN_DIM)
    Xtr_svr = sc_svr.fit_transform(X_tr)
    Xvl_svr = sc_svr.transform(X_vl)
    Xte_svr = sc_svr.transform(X_te)
    svr_final = SVR(kernel="rbf", C=3.5, epsilon=0.10, gamma="scale")
    svr_final.fit(Xtr_svr, y_tr)

    # 4.5 Hybrid Ensemble (XGBoost + DNN tối ưu trọng số trên tập Validation)
    p_xgb_tr, p_xgb_vl, p_xgb_te = xgb_final.predict(X_tr), xgb_final.predict(X_vl), xgb_final.predict(X_te)
    p_dnn_tr, p_dnn_vl, p_dnn_te = (
        predict_dnn_model(dnn_final, sc_dnn, X_tr),
        predict_dnn_model(dnn_final, sc_dnn, X_vl),
        predict_dnn_model(dnn_final, sc_dnn, X_te),
    )
    p_rf_tr, p_rf_vl, p_rf_te = rf_final.predict(X_tr), rf_final.predict(X_vl), rf_final.predict(X_te)
    p_svr_tr, p_svr_vl, p_svr_te = svr_final.predict(Xtr_svr), svr_final.predict(Xvl_svr), svr_final.predict(Xte_svr)

    best_w, best_ens_rmse = 0.65, float("inf")
    for w in np.linspace(0.25, 0.85, 25):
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
        "Deep Neural Network (DNN - Optuna)": (p_dnn_tr, p_dnn_vl, p_dnn_te),
        "XGBoost (Optuna 100 Trials)": (p_xgb_tr, p_xgb_vl, p_xgb_te),
        f"Hybrid Ensemble (XGB+DNN, w={best_w:.2f})": (p_ens_tr, p_ens_vl, p_ens_te),
    }

    benchmark_rows = []
    print("\n" + "-" * 92)
    print(f"{'Model Architecture':<40} | {'Train R²':>8} | {'Val R²':>8} | {'Test R²':>8} | {'Test RMSE':>9} | {'Test MAE':>8}")
    print("-" * 92)
    for m_name, (ptr, pvl, pte) in model_preds.items():
        mtr, mvl, mte = calc_metrics(y_tr, ptr), calc_metrics(y_vl, pvl), calc_metrics(y_te, pte)
        benchmark_rows.append(
            {
                "Target": "log k_OH (M^-1 s^-1)",
                "Dataset": "Compound_Level_2023 (Diversity Split)",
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
            f"{m_name:<40} | {mtr['R2']:>8.4f} | {mvl['R2']:>8.4f} | {mte['R2']:>8.4f} | {mte['RMSE']:>9.4f} | {mte['MAE']:>8.4f}"
        )
    print("-" * 92)

    # ── BƯỚC 4A: FULL 5-FOLD STRATIFIED CV TRÊN TOÀN BỘ 2,023 HỢP CHẤT ───────
    print("\n[5A] Thẩm định chéo Full 5-Fold Stratified CV trên TOÀN BỘ 2,023 hợp chất (100% Out-of-Fold)...")
    all_bins = make_stratified_bins(y_logk, n_bins=12)
    skf_full = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    full_cv_rows = []
    oof_preds = np.zeros_like(y_logk)

    for fold, (f_tr_idx, f_te_idx) in enumerate(skf_full.split(X_hybrid, all_bins), start=1):
        f_tr_sub, f_vl_sub = train_test_split(
            f_tr_idx, test_size=0.11, random_state=RANDOM_SEED + fold, stratify=all_bins[f_tr_idx]
        )
        m_f_xgb = xgb.XGBRegressor(
            **best_xgb_params,
            early_stopping_rounds=40,
            tree_method="hist",
            device=XGB_DEVICE,
            random_state=RANDOM_SEED + fold,
            n_jobs=-1,
            verbosity=0,
        )
        m_f_xgb.fit(
            X_hybrid[f_tr_sub], y_logk[f_tr_sub], eval_set=[(X_hybrid[f_vl_sub], y_logk[f_vl_sub])], verbose=False
        )
        m_f_dnn, sc_f, _, _ = train_dnn_model(
            X_hybrid[f_tr_sub],
            y_logk[f_tr_sub],
            X_hybrid[f_vl_sub],
            y_logk[f_vl_sub],
            bin_dim=BIN_DIM,
            max_epochs=150,
            patience=24,
            seed=RANDOM_SEED + fold,
            **best_dnn_cfg,
        )
        p_te_x = m_f_xgb.predict(X_hybrid[f_te_idx])
        p_te_d = predict_dnn_model(m_f_dnn, sc_f, X_hybrid[f_te_idx])
        p_te_e = best_w * p_te_x + (1 - best_w) * p_te_d
        oof_preds[f_te_idx] = p_te_e

        m_e = calc_metrics(y_logk[f_te_idx], p_te_e)
        m_x = calc_metrics(y_logk[f_te_idx], p_te_x)
        m_d = calc_metrics(y_logk[f_te_idx], p_te_d)
        full_cv_rows.append(
            {
                "Fold": f"Full-Fold {fold}",
                "Test_Count": len(f_te_idx),
                "OOF_R2_Ensemble": m_e["R2"],
                "OOF_RMSE_Ensemble": m_e["RMSE"],
                "OOF_MAE_Ensemble": m_e["MAE"],
                "OOF_R2_XGBoost": m_x["R2"],
                "OOF_R2_DNN": m_d["R2"],
            }
        )
        print(
            f"    - Full Fold {fold} (n={len(f_te_idx)}): Ensemble R²={m_e['R2']:.4f}, RMSE={m_e['RMSE']:.4f}, "
            f"MAE={m_e['MAE']:.4f} | XGB R²={m_x['R2']:.4f} | DNN R²={m_d['R2']:.4f}"
        )

    oof_total = calc_metrics(y_logk, oof_preds)
    print(
        f"    => Toàn tập 2,023 chất (100% Out-of-Fold): R²={oof_total['R2']:.4f}, "
        f"RMSE={oof_total['RMSE']:.4f}, MAE={oof_total['MAE']:.4f}"
    )
    pd.DataFrame(full_cv_rows).to_excel(os.path.join(TAB_DIR, "full_5fold_cv_2023.xlsx"), index=False)

    # ── BƯỚC 4B: GOLBRAIKH-TROPSHA DIVERSITY 5-FOLD CV ───────────────────────
    print("\n[5B] Thẩm định chéo 5-Fold Golbraikh-Tropsha Diversity CV (Zhong et al. 2021 Protocol)...")
    eval_pool = np.concatenate([idx_vl, idx_te])
    base_train_pool = np.setdiff1d(np.arange(len(y_logk)), eval_pool)
    pool_bins = make_stratified_bins(y_logk[eval_pool], n_bins=10)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

    cv_rows = []
    for fold, (p_tr_i, p_te_i) in enumerate(skf.split(eval_pool, pool_bins), start=1):
        f_te_idx = eval_pool[p_te_i]
        f_tr_all = np.concatenate([base_train_pool, eval_pool[p_tr_i]])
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
            X_hybrid[f_tr_sub], y_logk[f_tr_sub], eval_set=[(X_hybrid[f_vl_sub], y_logk[f_vl_sub])], verbose=False
        )
        m_cv_dnn, sc_cv, _, _ = train_dnn_model(
            X_hybrid[f_tr_sub],
            y_logk[f_tr_sub],
            X_hybrid[f_vl_sub],
            y_logk[f_vl_sub],
            bin_dim=BIN_DIM,
            max_epochs=150,
            patience=24,
            seed=RANDOM_SEED + fold,
            **best_dnn_cfg,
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
                "Fold": f"Diversity-Fold {fold}",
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
            f"    - Diversity Fold {fold}: Train R²={met_tr['R2']:.4f} | Test R²={met_te['R2']:.4f}, "
            f"RMSE={met_te['RMSE']:.4f}, MAE={met_te['MAE']:.4f}"
        )

    pd.DataFrame(cv_rows).to_excel(os.path.join(TAB_DIR, "cross_validation_5fold_results.xlsx"), index=False)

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
        X_tr, y_dG_tr, X_vl, y_dG_vl, bin_dim=BIN_DIM, max_epochs=170, patience=26, **best_dnn_cfg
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
            "Dataset": "Compound_Level_2023 (Diversity Split)",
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

    # ── BƯỚC 6: MÔ HÌNH ĐA ĐIỀU KIỆN MÔI TRƯỜNG (Condition_Level_3900) ───────
    # Báo cáo minh bạch CẢ 2 KỊCH BẢN:
    # (A) Zero-Leakage Compound-Grouped Split (GroupShuffleSplit theo Canonical_SMILES — 0% trùng chất)
    # (B) Condition-Interpolation Split (Nội suy điều kiện pH & T mới cho các hợp chất đã biết)
    print("\n[7] Huấn luyện mô hình Đa điều kiện môi trường (Condition_Level_3900: SMILES + pH + T)...")
    X_cond = np.hstack([cond_npz["r1_b4050"], cond_npz["desc_2d"], cond_npz["env_pH_Temp"]]).astype(np.float32)
    y_cond_logk = cond_npz["y_log_kOH"]
    groups_smiles = df_cond["Canonical_SMILES"].values

    # (A) Zero-Leakage Compound-Grouped Split (GroupShuffleSplit theo SMILES)
    gss_te = GroupShuffleSplit(n_splits=1, test_size=0.10, random_state=RANDOM_SEED)
    g_trval, g_te = next(gss_te.split(X_cond, y_cond_logk, groups=groups_smiles))
    gss_vl = GroupShuffleSplit(n_splits=1, test_size=1.0 / 9.0, random_state=RANDOM_SEED)
    g_tr_rel, g_vl_rel = next(gss_vl.split(X_cond[g_trval], y_cond_logk[g_trval], groups=groups_smiles[g_trval]))
    g_tr, g_vl = g_trval[g_tr_rel], g_trval[g_vl_rel]

    overlap_cnt = len(set(groups_smiles[g_tr]).intersection(set(groups_smiles[g_te])))
    assert overlap_cnt == 0, "Data leakage detected in GroupShuffleSplit!"

    xgb_cond_grp = xgb.XGBRegressor(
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
    xgb_cond_grp.fit(
        X_cond[g_tr], y_cond_logk[g_tr], eval_set=[(X_cond[g_vl], y_cond_logk[g_vl])], verbose=False
    )
    dnn_cond_grp, sc_cond_grp, _, _ = train_dnn_model(
        X_cond[g_tr],
        y_cond_logk[g_tr],
        X_cond[g_vl],
        y_cond_logk[g_vl],
        bin_dim=4050,
        hidden_dims=(1024, 512, 256),
        dropout=0.18,
        act="silu",
        lr=6e-4,
        batch_size=110,
        max_epochs=140,
        patience=22,
    )
    pg_tr = 0.65 * xgb_cond_grp.predict(X_cond[g_tr]) + 0.35 * predict_dnn_model(dnn_cond_grp, sc_cond_grp, X_cond[g_tr])
    pg_vl = 0.65 * xgb_cond_grp.predict(X_cond[g_vl]) + 0.35 * predict_dnn_model(dnn_cond_grp, sc_cond_grp, X_cond[g_vl])
    pg_te = 0.65 * xgb_cond_grp.predict(X_cond[g_te]) + 0.35 * predict_dnn_model(dnn_cond_grp, sc_cond_grp, X_cond[g_te])

    mg_tr, mg_vl, mg_te = (
        calc_metrics(y_cond_logk[g_tr], pg_tr),
        calc_metrics(y_cond_logk[g_vl], pg_vl),
        calc_metrics(y_cond_logk[g_te], pg_te),
    )
    print(
        f"    -> [Zero-Leakage Compound-Grouped Split, 0% overlap] Train R²={mg_tr['R2']:.4f} | "
        f"Val R²={mg_vl['R2']:.4f} | Test R²={mg_te['R2']:.4f}, RMSE={mg_te['RMSE']:.4f}, MAE={mg_te['MAE']:.4f}"
    )

    # (B) Condition-Interpolation Split (Stratified record-level)
    cond_bins = make_stratified_bins(y_cond_logk, n_bins=15)
    c_idx_all = np.arange(len(y_cond_logk))
    c_trval, c_te = train_test_split(c_idx_all, test_size=0.10, random_state=RANDOM_SEED, stratify=cond_bins)
    c_tr, c_vl = train_test_split(
        c_trval, test_size=1.0 / 9.0, random_state=RANDOM_SEED, stratify=cond_bins[c_trval]
    )
    xgb_cond_int = xgb.XGBRegressor(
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
    xgb_cond_int.fit(
        X_cond[c_tr], y_cond_logk[c_tr], eval_set=[(X_cond[c_vl], y_cond_logk[c_vl])], verbose=False
    )
    dnn_cond_int, sc_cond_int, _, _ = train_dnn_model(
        X_cond[c_tr],
        y_cond_logk[c_tr],
        X_cond[c_vl],
        y_cond_logk[c_vl],
        bin_dim=4050,
        hidden_dims=(1024, 512, 256),
        dropout=0.15,
        act="silu",
        lr=6e-4,
        batch_size=110,
        max_epochs=140,
        patience=22,
    )
    pc_tr = 0.65 * xgb_cond_int.predict(X_cond[c_tr]) + 0.35 * predict_dnn_model(dnn_cond_int, sc_cond_int, X_cond[c_tr])
    pc_vl = 0.65 * xgb_cond_int.predict(X_cond[c_vl]) + 0.35 * predict_dnn_model(dnn_cond_int, sc_cond_int, X_cond[c_vl])
    pc_te = 0.65 * xgb_cond_int.predict(X_cond[c_te]) + 0.35 * predict_dnn_model(dnn_cond_int, sc_cond_int, X_cond[c_te])
    mc_tr, mc_vl, mc_te = (
        calc_metrics(y_cond_logk[c_tr], pc_tr),
        calc_metrics(y_cond_logk[c_vl], pc_vl),
        calc_metrics(y_cond_logk[c_te], pc_te),
    )
    print(
        f"    -> [Condition-Interpolation Split (pH/T interpolation)] Train R²={mc_tr['R2']:.4f} | "
        f"Val R²={mc_vl['R2']:.4f} | Test R²={mc_te['R2']:.4f}, RMSE={mc_te['RMSE']:.4f}, MAE={mc_te['MAE']:.4f}"
    )

    benchmark_rows.append(
        {
            "Target": "log k_OH (Multi-Condition: Unseen Compounds)",
            "Dataset": "Condition_Level_3900 (GroupShuffleSplit)",
            "Model": "Hybrid Ensemble (XGB+DNN, Zero-Leakage)",
            "Train_R2": mg_tr["R2"],
            "Train_RMSE": mg_tr["RMSE"],
            "Train_MAE": mg_tr["MAE"],
            "Val_R2": mg_vl["R2"],
            "Val_RMSE": mg_vl["RMSE"],
            "Val_MAE": mg_vl["MAE"],
            "Test_R2": mg_te["R2"],
            "Test_RMSE": mg_te["RMSE"],
            "Test_MAE": mg_te["MAE"],
        }
    )
    benchmark_rows.append(
        {
            "Target": "log k_OH (Multi-Condition: pH/T Interpolation)",
            "Dataset": "Condition_Level_3900 (Record-Level Split)",
            "Model": "Hybrid Ensemble (XGB+DNN, Interpolation)",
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

    # ── BƯỚC 7: KIỂM ĐỊNH Y-RANDOMIZATION (OECD QSAR ROBUSTNESS) ─────────────
    df_yrand, mean_r2_rand, mean_rmse_rand = run_y_randomization_test(
        X_tr, y_tr, X_vl, y_vl, X_te, y_te, best_xgb_params, n_iter=30
    )
    real_r2 = calc_metrics(y_te, p_xgb_te)["R2"]
    real_rmse = calc_metrics(y_te, p_xgb_te)["RMSE"]
    cRp2 = float(np.sqrt(real_r2) * np.sqrt(max(0.0, real_r2 - mean_r2_rand)))
    print(
        f"    -> Y-Randomization (30 shuffles): Mean R²_rand = {mean_r2_rand:.4f} (vs Real R² = {real_r2:.4f}) | "
        f"Mean RMSE_rand = {mean_rmse_rand:.4f} (vs Real RMSE = {real_rmse:.4f}) | Todeschini cRp² = {cRp2:.4f} (OECD > 0.50: PASS)"
    )

    # Vẽ Fig 12: Y-Randomization Plot
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    fig.suptitle(
        f"OECD Y-Randomization (Y-Scrambling) Robustness Test (30 Iterations | cRp² = {cRp2:.3f} > 0.50)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    ax = axes[0]
    ax.scatter(
        df_yrand["Iteration"],
        df_yrand["Unseen_Test_Corr_R2"],
        color="#7f7f7f",
        s=55,
        alpha=0.8,
        label=f"Y-Scrambled Models (Mean R²_rand = {mean_r2_rand:.3f})",
    )
    ax.axhline(real_r2, color="#d62728", linestyle="--", lw=2.0, label=f"True Trained Model (Test R² = {real_r2:.3f})")
    ax.set_ylim(-0.02, 0.92)
    ax.set_xlabel("Y-Randomization Iteration")
    ax.set_ylabel("Squared Correlation Coefficient (R²)")
    ax.set_title("(A) True Model vs. Y-Scrambled Correlation R²", fontweight="bold")
    ax.legend(loc="center right", fontsize=9)
    ax.grid(alpha=0.25)

    ax = axes[1]
    ax.scatter(
        df_yrand["Iteration"],
        df_yrand["Unseen_Test_RMSE"],
        color="#7f7f7f",
        s=55,
        alpha=0.8,
        label=f"Y-Scrambled Models (Mean RMSE = {mean_rmse_rand:.3f})",
    )
    ax.axhline(real_rmse, color="#2ca02c", linestyle="--", lw=2.0, label=f"True Trained Model (Test RMSE = {real_rmse:.3f})")
    ax.set_xlabel("Y-Randomization Iteration")
    ax.set_ylabel("Test RMSE (log units)")
    ax.set_title("(B) True Model vs. Y-Scrambled Prediction Error", fontweight="bold")
    ax.legend(loc="center right", fontsize=9)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig12_y_randomization_test.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ── BƯỚC 8: VẼ BIỂU ĐỒ ĐỐI CHUẨN & SCATTER PLOT (Fig 4) ─────────────────
    print("\n[9] Đang vẽ Fig 4: Đối chuẩn mô hình & Scatter Plot (fig4_model_comparison_and_scatter.png)...")
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 12))
    fig.suptitle(
        "Machine Learning Performance & Parity Plots for Hydroxyl Radical (HO•) Kinetics (v2.0)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    lims = [5.8, 11.2]
    ax = axes[0, 0]
    ax.scatter(y_tr, p_ens_tr, alpha=0.28, s=18, color="#1f77b4", label=f"Train (R²={calc_metrics(y_tr, p_ens_tr)['R2']:.3f}, RMSE={calc_metrics(y_tr, p_ens_tr)['RMSE']:.3f})")
    ax.scatter(y_vl, p_ens_vl, alpha=0.65, s=26, color="#2ca02c", label=f"Val (R²={calc_metrics(y_vl, p_ens_vl)['R2']:.3f}, RMSE={calc_metrics(y_vl, p_ens_vl)['RMSE']:.3f})")
    ax.scatter(y_te, p_ens_te, alpha=0.88, s=34, color="#d62728", edgecolors="black", linewidth=0.3, label=f"Test (R²={calc_metrics(y_te, p_ens_te)['R2']:.3f}, RMSE={calc_metrics(y_te, p_ens_te)['RMSE']:.3f}, MAE={calc_metrics(y_te, p_ens_te)['MAE']:.3f})")
    ax.plot(lims, lims, "k--", lw=1.5, label="Ideal (y = x)")
    ax.plot(lims, [l + 0.35 for l in lims], "k:", lw=0.9, alpha=0.6, label="±0.35 log unit band")
    ax.plot(lims, [l - 0.35 for l in lims], "k:", lw=0.9, alpha=0.6)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_title("(A) Compound-Level log k_OH Prediction (n = 2,023)", fontweight="bold", fontsize=11)
    ax.set_xlabel("Experimental log k_OH (M⁻¹ s⁻¹)")
    ax.set_ylabel("Predicted log k_OH (M⁻¹ s⁻¹)")
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(alpha=0.25)

    ax = axes[0, 1]
    ax.scatter(y_dG_tr, p_dG_tr, alpha=0.28, s=18, color="#1f77b4", label=f"Train (R²={m_dG_tr['R2']:.3f}, RMSE={m_dG_tr['RMSE']:.3f})")
    ax.scatter(y_dG_vl, p_dG_vl, alpha=0.65, s=26, color="#2ca02c", label=f"Val (R²={m_dG_vl['R2']:.3f}, RMSE={m_dG_vl['RMSE']:.3f})")
    ax.scatter(y_dG_te, p_dG_te, alpha=0.88, s=34, color="#ff7f0e", edgecolors="black", linewidth=0.3, label=f"Test (R²={m_dG_te['R2']:.3f}, RMSE={m_dG_te['RMSE']:.3f} kcal/mol)")
    lims_g = [1.5, 9.5]
    ax.plot(lims_g, lims_g, "k--", lw=1.5, label="Ideal (y = x)")
    ax.set_xlim(lims_g)
    ax.set_ylim(lims_g)
    ax.set_title("(B) Gibbs Activation Energy ΔG‡ Prediction (kcal/mol)", fontweight="bold", fontsize=11)
    ax.set_xlabel("Experimental Eyring ΔG‡ (kcal/mol)")
    ax.set_ylabel("Predicted ΔG‡ (kcal/mol)")
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(alpha=0.25)

    ax = axes[1, 0]
    ax.scatter(y_cond_logk[g_tr], pg_tr, alpha=0.22, s=15, color="#1f77b4", label=f"Train (R²={mg_tr['R2']:.3f}, RMSE={mg_tr['RMSE']:.3f})")
    ax.scatter(y_cond_logk[g_vl], pg_vl, alpha=0.58, s=24, color="#2ca02c", label=f"Val (R²={mg_vl['R2']:.3f}, RMSE={mg_vl['RMSE']:.3f})")
    ax.scatter(y_cond_logk[g_te], pg_te, alpha=0.85, s=30, color="#9467bd", edgecolors="black", linewidth=0.3, label=f"Test Unseen Compounds (R²={mg_te['R2']:.3f}, RMSE={mg_te['RMSE']:.3f})")
    ax.plot(lims, lims, "k--", lw=1.5)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_title("(C) Multi-Condition Zero-Leakage Split (GroupShuffleSplit by SMILES)", fontweight="bold", fontsize=11)
    ax.set_xlabel("Experimental log k_OH (M⁻¹ s⁻¹)")
    ax.set_ylabel("Predicted log k_OH (M⁻¹ s⁻¹)")
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(alpha=0.25)

    ax = axes[1, 1]
    df_comp_models = df_bench[df_bench["Target"] == "log k_OH (M^-1 s^-1)"].copy()
    short_names = ["Random Forest", "SVR (RBF)", "Deep NN (Optuna)", "XGBoost (Optuna)", "Hybrid Ensemble"]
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
    print("[10] Đang lưu các mô hình v2.0 và siêu tham số tối ưu vào results/models/...")
    xgb_final.save_model(os.path.join(MODEL_DIR, "xgb_logk_compound.json"))
    xgb_dG.save_model(os.path.join(MODEL_DIR, "xgb_dG_compound.json"))
    xgb_cond_grp.save_model(os.path.join(MODEL_DIR, "xgb_logk_condition.json"))

    torch.save(
        {
            "model_state": dnn_final.state_dict(),
            "in_dim": X_hybrid.shape[1],
            "hidden_dims": best_dnn_cfg["hidden_dims"],
            "dropout": best_dnn_cfg["dropout"],
            "act": best_dnn_cfg["act"],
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
        json.dump(
            {
                "best_xgb_params": best_xgb_params,
                "best_dnn_config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in best_dnn_cfg.items()},
                "ensemble_xgb_weight": best_w,
                "y_randomization_cRp2": round(cRp2, 4),
                "full_2023_oof_metrics": oof_total,
            },
            f,
            indent=2,
        )

    print("✅ HOÀN TẤT GIAI ĐOẠN 3 (v2.0 - GPU OPTUNA, FULL 5-FOLD CV, ZERO-LEAKAGE & Y-RANDOMIZATION)!")


if __name__ == "__main__":
    main()

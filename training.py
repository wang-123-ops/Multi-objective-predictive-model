import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
import joblib
import scipy.io as sio

try:
    from tqdm import tqdm
    USE_TQDM = True
except ImportError:
    USE_TQDM = False
    print("提示：未安装 tqdm，将不显示进度条。")

# ============================================================
# 0. 全局设置
# ============================================================
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

FORCE_CPU = True
DEVICE = torch.device("cpu") if FORCE_CPU or not torch.cuda.is_available() else torch.device("cuda")

print("=" * 78)
print("Deep Koopman 完整区间 (410-430 K)：WindowDataset + 五项损失")
print("=" * 78)
print("Device:", DEVICE)

# ============================================================
# 1. 维度与超参数
# ============================================================
BASE_DIM = 18
TARGET_DIM = 3
CONTROL_DIM = 1
EXTRA_DIM = 17

LIFT_DIM = BASE_DIM + EXTRA_DIM
TOTAL_DIM = LIFT_DIM + CONTROL_DIM

TRAJ_LEN = 300
BATCH_SIZE = 256
EPOCHS = 100
LR = 1e-3

R_STEP = 5
W_LR = 0.1
W_PR = 0.1

TARGET_NAMES = ["Kappa", "Yield", "E_net"]

BASE_NAMES = (
    [f"rho_s{i}" for i in range(5)]
    + [f"rho_e{i}" for i in range(6)]
    + [f"rho_f{i}" for i in range(6)]
    + ["Tc"]
)
assert len(BASE_NAMES) == 18

# ============================================================
# 2. 物理常量
# ============================================================
Delta_HR = -581.0
U_H = 827.0
Vc = 0.55
Ve = 0.108
Vf = 2.25
phi = 0.35
eta = 0.65
DE = 500.0
cps = 1.5
cpe = 4.2
cpf = 4.2
Ms = 500.0
Me = 150.0
Mf = 2250.0
dt = 1.0

A1 = np.array([0.395, 1.46e11, 28.1, 7.08, 5830.0])
A2 = np.array([12.5, 1.87, 125.0, 47.9, 3.23e16])
E1 = np.array([29.3, 115.0, 34.7, 25.1, 73.3])
E2 = np.array([31.4, 37.7, 41.9, 37.7, 167.0])

INITIAL_SOLID_TOTAL = 25.4 + 101.5 + 207.5 + 12.0 + 129.0 + 101.4

# ============================================================
# 3. Dataset
# ============================================================
class WindowDataset(Dataset):
    def __init__(self, X, U, traj_len, R):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.U = torch.tensor(U, dtype=torch.float32)
        self.traj_len = traj_len
        self.R = R

        n_traj = len(X) // traj_len
        if n_traj * traj_len != len(X):
            raise ValueError("样本数不能被轨迹长度整除。")

        starts = []
        for t in range(n_traj):
            base = t * traj_len
            for i in range(traj_len - R):
                starts.append(base + i)
        self.starts = starts

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, idx):
        s = self.starts[idx]
        x_seq = self.X[s:s + self.R + 1]
        u_seq = self.U[s:s + self.R]
        return u_seq, x_seq

# ============================================================
# 4. Koopman 模型
# ============================================================
class KoopmanModel(nn.Module):
    def __init__(self, input_dim=18, control_dim=1, extra_dim=17):
        super().__init__()
        self.input_dim = input_dim
        self.control_dim = control_dim
        self.extra_dim = extra_dim
        self.lift_dim = input_dim + extra_dim
        self.total_dim = self.lift_dim + control_dim

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, self.lift_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(self.lift_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, input_dim)
        )
        self.A = nn.Parameter(torch.empty(self.lift_dim, self.lift_dim))
        self.B = nn.Parameter(torch.empty(self.lift_dim, self.control_dim))
        nn.init.orthogonal_(self.A)
        nn.init.xavier_uniform_(self.B)

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def koopman_step(self, z, u):
        return z @ self.A.T + u @ self.B.T

    def rollout_z(self, z0, u_seq):
        z = z0
        R = u_seq.shape[1]
        for s in range(R):
            z = z @ self.A.T + u_seq[:, s, :] @ self.B.T
        return z

    @torch.no_grad()
    def one_step_prediction(self, u, x):
        z = self.encoder(x)
        z_next = self.koopman_step(z, u)
        return self.decoder(z_next)

    @torch.no_grad()
    def multi_step_prediction(self, x0, u_seq):
        self.eval()
        x = x0.reshape(1, -1)
        trajectory = []
        for t in range(len(u_seq)):
            u = u_seq[t].reshape(1, -1)
            x = self.one_step_prediction(u, x)
            trajectory.append(x.squeeze(0).cpu().numpy())
        return np.asarray(trajectory)

# ============================================================
# 5. 目标重构函数
# ============================================================
def calculate_kappa_yield_from_base(base_states):
    base_states = np.asarray(base_states, dtype=np.float64)
    rho_s = base_states[:, 0:5]
    solid_sum = np.sum(rho_s, axis=1)
    kappa = (rho_s[:, 0] + rho_s[:, 1]) / (0.00153 * np.maximum(solid_sum, 1e-12))
    current_solid_total = solid_sum + 101.4
    yield_value = (current_solid_total / INITIAL_SOLID_TOTAL) * 100.0
    return np.column_stack([kappa, yield_value])

def calculate_targets_from_states_and_controls(base_states, u_seq, dt=1.0, initial_energy=0.0):
    base_states = np.asarray(base_states, dtype=np.float64)
    u_seq = np.asarray(u_seq, dtype=np.float64).reshape(-1)
    n = len(base_states)
    if n == 0:
        raise ValueError("base_states 不能为空。")

    ky = calculate_kappa_yield_from_base(base_states)

    E_steam = 0.0
    E_reaction = 0.0
    E_net = np.zeros(n, dtype=np.float64)
    E_net[0] = initial_energy

    if len(u_seq) not in (n, n - 1):
        raise ValueError(f"状态数={n}时，控制数必须为 {n-1} 或 {n}，当前={len(u_seq)}")
    u_for_step = u_seq

    for t in range(n - 1):
        rho_s = base_states[t, 0:5]
        rho_e = base_states[t, 5:11]
        Tc = base_states[t, 17]
        Tf = u_for_step[t]

        k1_calc = A1 * np.exp(-E1 / (0.008314 * max(Tc, 1e-8)))
        k2_calc = A2 * np.exp(-E2 / (0.008314 * max(Tc, 1e-8)))
        sqrt_e0 = np.sqrt(max(rho_e[0], 0.0))
        sqrt_e2 = np.sqrt(max(rho_e[2], 0.0))
        Rs = -0.9 * (k1_calc * rho_e[0] + k2_calc * sqrt_e0 * sqrt_e2) * rho_s

        current_solid_total = np.sum(rho_s) + 101.4
        current_pulp_mass = current_solid_total * Vc

        dE_steam = U_H * Vc * (Tf - Tc) * dt / (current_pulp_mass + 1e-6)
        E_steam += dE_steam

        total_reaction_rate = np.sum(Rs)
        dE_reaction = -Delta_HR * total_reaction_rate * Vc * dt / (current_pulp_mass + 1e-6)
        E_reaction += dE_reaction

        E_net[t + 1] = E_steam - E_reaction

    return np.column_stack([ky, E_net])

def calculate_transition_targets(x0_phys, next_states, u_seq, dt=1.0):
    x0_phys = np.asarray(x0_phys, dtype=np.float64).reshape(1, -1)
    next_states = np.asarray(next_states, dtype=np.float64)
    full_states = np.vstack([x0_phys, next_states])
    full_u = np.asarray(u_seq, dtype=np.float64).reshape(-1)

    if len(full_states) != len(full_u) + 1:
        raise ValueError("递推目标计算要求 len(states)=len(u_seq)+1")

    full_targets = calculate_targets_from_states_and_controls(
        full_states, full_u, dt=dt, initial_energy=0.0
    )
    return full_targets[1:]

# ============================================================
# 6. 读取数据
# ============================================================
TRAIN_FILE = "train_data_fullrange.csv"
VAL_FILE = "val_data_fullrange.csv"
TEST_FILE = "test_data_fullrange.csv"
META_FILE = "data_metadata_fullrange.json"

if not os.path.exists(TRAIN_FILE):
    raise FileNotFoundError(f"找不到 {TRAIN_FILE}，请先运行 DATA.py。")

train_raw = pd.read_csv(TRAIN_FILE, header=None).values
val_raw = pd.read_csv(VAL_FILE, header=None).values
test_raw = pd.read_csv(TEST_FILE, header=None).values

def split_43(data):
    return (data[:, 0:18], data[:, 18:36], data[:, 36:39],
            data[:, 39:42], data[:, 42:43])

X_train, Y_train, X_target_train, Y_target_train, U_train = split_43(train_raw)
X_val, Y_val, X_target_val, Y_target_val, U_val = split_43(val_raw)
X_test, Y_test, X_target_test, Y_target_test, U_test = split_43(test_raw)

with open(META_FILE, "r", encoding="utf-8") as f:
    meta = json.load(f)

TEST_TF_VALUES = np.array(meta["test_tf_values"], dtype=np.float64)
TRAIN_TF_VALUES = np.array(meta["train_tf_values"], dtype=np.float64)
VAL_TF_VALUES = np.array(meta["val_tf_values"], dtype=np.float64)

print(f"\n训练集轨迹数: {len(X_train) // TRAJ_LEN}")
print(f"验证集轨迹数: {len(X_val) // TRAJ_LEN}")
print(f"测试集轨迹数: {len(X_test) // TRAJ_LEN}")
print(f"采样范围: Tf ∈ [{meta['tf_low']}, {meta['tf_high']}] K")

# ============================================================
# 7. 归一化
# ============================================================
scaler_X = MinMaxScaler()
scaler_U = MinMaxScaler()
scaler_X.fit(np.vstack([X_train, Y_train]))
scaler_U.fit(U_train)

X_train_norm = scaler_X.transform(X_train)
Y_train_norm = scaler_X.transform(Y_train)
U_train_norm = scaler_U.transform(U_train)

X_val_norm = scaler_X.transform(X_val)
Y_val_norm = scaler_X.transform(Y_val)
U_val_norm = scaler_U.transform(U_val)

X_test_norm = scaler_X.transform(X_test)
Y_test_norm = scaler_X.transform(Y_test)
U_test_norm = scaler_U.transform(U_test)

# ============================================================
# 8. DataLoader
# ============================================================
train_loader = DataLoader(
    WindowDataset(X_train_norm, U_train_norm, TRAJ_LEN, R_STEP),
    batch_size=BATCH_SIZE, shuffle=True
)
val_loader = DataLoader(
    WindowDataset(X_val_norm, U_val_norm, TRAJ_LEN, R_STEP),
    batch_size=BATCH_SIZE, shuffle=False
)

print(f"\nR_STEP={R_STEP}")
print(f"训练窗口数：{len(train_loader.dataset)}")
print(f"验证窗口数：{len(val_loader.dataset)}")

# ============================================================
# 9. 模型、优化器
# ============================================================
model = KoopmanModel(input_dim=BASE_DIM, control_dim=CONTROL_DIM, extra_dim=EXTRA_DIM).to(DEVICE)
print("\n模型结构：")
print(model)
print(f"LIFT_DIM={LIFT_DIM}, A={LIFT_DIM}x{LIFT_DIM}, B={LIFT_DIM}x{CONTROL_DIM}")

criterion_mse = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="min", factor=0.5, patience=5
)

w_R, w_L, w_P = 1.0, 1.0, 0.1

train_losses_R, train_losses_L, train_losses_P = [], [], []
train_losses_LR, train_losses_PR = [], []
train_losses_total = []
val_losses_R, val_losses_L, val_losses_P = [], [], []
val_losses_LR, val_losses_PR = [], []
val_losses_total = []

best_val_loss = float("inf")
best_model_path = "best_koopman_model_fullrange.pth"

# ============================================================
# 10. 训练
# ============================================================
print("\n开始训练：")

for epoch in range(EPOCHS):
    model.train()
    ep_R, ep_L, ep_P, ep_LR, ep_PR = 0.0, 0.0, 0.0, 0.0, 0.0

    pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{EPOCHS}") if USE_TQDM else train_loader

    for u_batch, x_seq in pbar:
        u_batch = u_batch.to(DEVICE)
        x_seq = x_seq.to(DEVICE)

        optimizer.zero_grad()

        x0 = x_seq[:, 0, :]
        u0 = u_batch[:, 0, :]
        x1 = x_seq[:, 1, :]

        z0 = model.encoder(x0)
        x0_recon = model.decoder(z0)
        loss_R = criterion_mse(x0_recon, x0)

        z1_pred = model.koopman_step(z0, u0)
        z1_true = model.encoder(x1)
        loss_L = criterion_mse(z1_pred, z1_true)

        x1_pred = model.decoder(z1_pred)
        loss_P = criterion_mse(x1_pred, x1)

        zR_pred = model.rollout_z(z0, u_batch)
        zR_true = model.encoder(x_seq[:, -1, :])
        loss_LR = criterion_mse(zR_pred, zR_true)

        xR_pred = model.decoder(zR_pred)
        loss_PR = criterion_mse(xR_pred, x_seq[:, -1, :])

        total_loss = w_R * loss_R + w_L * loss_L + w_P * loss_P + W_LR * loss_LR + W_PR * loss_PR
        total_loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        ep_R += loss_R.item()
        ep_L += loss_L.item()
        ep_P += loss_P.item()
        ep_LR += loss_LR.item()
        ep_PR += loss_PR.item()

    n = len(train_loader)
    avg_train_R = ep_R / n
    avg_train_L = ep_L / n
    avg_train_P = ep_P / n
    avg_train_LR = ep_LR / n
    avg_train_PR = ep_PR / n
    avg_train_total = (w_R * avg_train_R + w_L * avg_train_L + w_P * avg_train_P
                       + W_LR * avg_train_LR + W_PR * avg_train_PR)

    train_losses_R.append(avg_train_R)
    train_losses_L.append(avg_train_L)
    train_losses_P.append(avg_train_P)
    train_losses_LR.append(avg_train_LR)
    train_losses_PR.append(avg_train_PR)
    train_losses_total.append(avg_train_total)

    model.eval()
    v_R, v_L, v_P, v_LR, v_PR = 0.0, 0.0, 0.0, 0.0, 0.0
    with torch.no_grad():
        for u_batch, x_seq in val_loader:
            u_batch = u_batch.to(DEVICE)
            x_seq = x_seq.to(DEVICE)

            x0 = x_seq[:, 0, :]
            u0 = u_batch[:, 0, :]
            x1 = x_seq[:, 1, :]

            z0 = model.encoder(x0)
            v_R += criterion_mse(model.decoder(z0), x0).item()

            z1_pred = model.koopman_step(z0, u0)
            v_L += criterion_mse(z1_pred, model.encoder(x1)).item()

            x1_pred = model.decoder(z1_pred)
            v_P += criterion_mse(x1_pred, x1).item()

            zR_pred = model.rollout_z(z0, u_batch)
            v_LR += criterion_mse(zR_pred, model.encoder(x_seq[:, -1, :])).item()

            xR_pred = model.decoder(zR_pred)
            v_PR += criterion_mse(xR_pred, x_seq[:, -1, :]).item()

    nv = len(val_loader)
    avg_val_R = v_R / nv
    avg_val_L = v_L / nv
    avg_val_P = v_P / nv
    avg_val_LR = v_LR / nv
    avg_val_PR = v_PR / nv
    avg_val_total = (w_R * avg_val_R + w_L * avg_val_L + w_P * avg_val_P
                     + W_LR * avg_val_LR + W_PR * avg_val_PR)

    val_losses_R.append(avg_val_R)
    val_losses_L.append(avg_val_L)
    val_losses_P.append(avg_val_P)
    val_losses_LR.append(avg_val_LR)
    val_losses_PR.append(avg_val_PR)
    val_losses_total.append(avg_val_total)

    scheduler.step(avg_val_total)

    if avg_val_total < best_val_loss:
        best_val_loss = avg_val_total
        torch.save(model.state_dict(), best_model_path)

    print(f"Epoch {epoch + 1:3d} | Train={avg_train_total:.4e} "
          f"(R={avg_train_R:.3e},L={avg_train_L:.3e},P={avg_train_P:.3e},"
          f"LR={avg_train_LR:.3e},PR={avg_train_PR:.3e}) | "
          f"Val={avg_val_total:.4e} | lr={optimizer.param_groups[0]['lr']:.3e}")

# ============================================================
# 11. 加载最佳模型
# ============================================================
model.load_state_dict(torch.load(best_model_path, map_location=DEVICE))
model.eval()
print(f"\n训练完成。最佳模型：{best_model_path}")

# ============================================================
# 12. 保存损失明细与曲线
# ============================================================
loss_df = pd.DataFrame({
    "epoch": range(1, EPOCHS + 1),
    "train_loss_R": train_losses_R,
    "train_loss_L": train_losses_L,
    "train_loss_P": train_losses_P,
    "train_loss_LR": train_losses_LR,
    "train_loss_PR": train_losses_PR,
    "train_loss_total": train_losses_total,
    "val_loss_R": val_losses_R,
    "val_loss_L": val_losses_L,
    "val_loss_P": val_losses_P,
    "val_loss_LR": val_losses_LR,
    "val_loss_PR": val_losses_PR,
    "val_loss_total": val_losses_total,
})
loss_df.to_csv("training_losses_details_fullrange.csv", index=False)

plt.figure(figsize=(10, 5))
plt.plot(train_losses_total, label="Train Total")
plt.plot(val_losses_total, label="Val Total")
plt.xlabel("Epoch"); plt.ylabel("Loss")
plt.title("Training/Validation Loss (Full range 410-430 K)")
plt.legend(); plt.grid(True); plt.tight_layout()
plt.savefig("training_loss_total_fullrange.png", dpi=150)
plt.close()

plt.figure(figsize=(12, 6))
plt.plot(train_losses_R, label="Train R")
plt.plot(train_losses_L, label="Train L")
plt.plot(train_losses_P, label="Train P")
plt.plot(train_losses_LR, label="Train LR")
plt.plot(train_losses_PR, label="Train PR")
plt.plot(val_losses_R, "--", label="Val R")
plt.plot(val_losses_L, "--", label="Val L")
plt.plot(val_losses_P, "--", label="Val P")
plt.plot(val_losses_LR, "--", label="Val LR")
plt.plot(val_losses_PR, "--", label="Val PR")
plt.xlabel("Epoch"); plt.ylabel("Loss")
plt.title("Loss Components (Full range 410-430 K)")
plt.legend(); plt.grid(True); plt.tight_layout()
plt.savefig("training_loss_components_fullrange.png", dpi=150)
plt.close()

# ============================================================
# 13. 保存归一化器
# ============================================================
joblib.dump(scaler_X, "scaler_X_fullrange.pkl")
joblib.dump(scaler_U, "scaler_U_fullrange.pkl")
sio.savemat("scalers_fullrange.mat", {
    "X_min": scaler_X.data_min_, "X_max": scaler_X.data_max_,
    "U_min": scaler_U.data_min_, "U_max": scaler_U.data_max_
})

# ============================================================
# 14. 物理目标公式一致性检查
# ============================================================
print("\n================ 物理目标公式一致性检查 ================")
check_X = X_test[0:TRAJ_LEN]
check_U = U_test[0:TRAJ_LEN].reshape(-1)
recomputed_check = calculate_targets_from_states_and_controls(check_X, check_U)
stored_check = X_target_test[0:TRAJ_LEN]
check_diff = np.max(np.abs(recomputed_check - stored_check), axis=0)
for i, name in enumerate(TARGET_NAMES):
    print(f"{name:8s}: 最大绝对误差 = {check_diff[i]:.6e}")
pd.DataFrame({
    "target": TARGET_NAMES,
    "max_abs_difference": check_diff
}).to_csv("target_formula_consistency_check_fullrange.csv", index=False)

# ============================================================
# 15. 当前 18 维状态重构评估
# ============================================================
print("\n================ 当前18维状态重构评估 ================")
X_reconstructed = []
with torch.no_grad():
    for i in range(0, len(X_test_norm), BATCH_SIZE):
        batch = torch.tensor(X_test_norm[i:i + BATCH_SIZE], dtype=torch.float32, device=DEVICE)
        z = model.encoder(batch)
        recon = model.decoder(z)
        X_reconstructed.append(recon.cpu().numpy())
X_reconstructed = np.concatenate(X_reconstructed, axis=0)
X_reconstructed_phys = scaler_X.inverse_transform(X_reconstructed)
X_test_phys = scaler_X.inverse_transform(X_test_norm)

rmse_base = np.sqrt(np.mean((X_reconstructed_phys - X_test_phys) ** 2, axis=0))
for i, name in enumerate(BASE_NAMES):
    print(f"{name:10s}: RMSE = {rmse_base[i]:.6e}")
pd.DataFrame({"state": BASE_NAMES, "reconstruction_RMSE": rmse_base}).to_csv(
    "base18_reconstruction_rmse_fullrange.csv", index=False)

# ============================================================
# 16. 三目标物理耦合重构
# ============================================================
print("\n================ 三目标物理耦合重构 ================")
n_test_traj = len(X_test) // TRAJ_LEN
pred_targets_current_all = []
true_targets_current_all = []

for traj_idx in range(n_test_traj):
    start = traj_idx * TRAJ_LEN
    end = start + TRAJ_LEN
    pred_base_traj = X_reconstructed_phys[start:end]
    u_traj = U_test[start:end].reshape(-1)
    pred_targets_traj = calculate_targets_from_states_and_controls(pred_base_traj, u_traj)
    true_targets_traj = X_target_test[start:end]
    pred_targets_current_all.append(pred_targets_traj)
    true_targets_current_all.append(true_targets_traj)

pred_targets_current = np.vstack(pred_targets_current_all)
true_targets_current = np.vstack(true_targets_current_all)
target_rmse = np.sqrt(np.mean((pred_targets_current - true_targets_current) ** 2, axis=0))
for i, name in enumerate(TARGET_NAMES):
    print(f"{name:10s}: RMSE = {target_rmse[i]:.6e}")

pd.DataFrame({
    "Kappa_true": true_targets_current[:, 0],
    "Kappa_pred": pred_targets_current[:, 0],
    "Yield_true": true_targets_current[:, 1],
    "Yield_pred": pred_targets_current[:, 1],
    "E_net_true": true_targets_current[:, 2],
    "E_net_pred": pred_targets_current[:, 2]
}).to_csv("derived_targets_reconstruction_fullrange.csv", index=False)

pd.DataFrame({"target": TARGET_NAMES, "RMSE": target_rmse}).to_csv(
    "derived_target_rmse_fullrange.csv", index=False)

# ============================================================
# 17. 递推预测评估（含逐轨迹 RMSE / RRMSE）
# ============================================================
print("\n================ 递推预测评估 ================")
all_pred_base, all_true_base = [], []
all_pred_targets, all_true_targets = [], []
rmse_base_recursive = []
rmse_target_recursive = []
per_traj_rmse = []
per_traj_rrmse = []

for traj_idx in range(n_test_traj):
    start = traj_idx * TRAJ_LEN
    end = start + TRAJ_LEN

    x0_norm = torch.tensor(X_test_norm[start], dtype=torch.float32, device=DEVICE)
    u_seq_norm = torch.tensor(U_test_norm[start:end], dtype=torch.float32, device=DEVICE)

    pred_base_norm = model.multi_step_prediction(x0_norm, u_seq_norm)
    pred_base_phys = scaler_X.inverse_transform(pred_base_norm)
    true_base_phys = Y_test[start:end]

    u_seq_phys = U_test[start:end].reshape(-1)
    pred_targets = calculate_transition_targets(X_test[start], pred_base_phys, u_seq_phys)
    true_targets = Y_target_test[start:end]

    all_pred_base.append(pred_base_phys)
    all_true_base.append(true_base_phys)
    all_pred_targets.append(pred_targets)
    all_true_targets.append(true_targets)

    rmse_base_recursive.append(np.sqrt(np.mean((pred_base_phys - true_base_phys) ** 2, axis=0)))
    rmse_target_recursive.append(np.sqrt(np.mean((pred_targets - true_targets) ** 2, axis=0)))

    rmse_row, rrmse_row = [], []
    for k in range(3):
        diff = pred_targets[:, k] - true_targets[:, k]
        rmse_val = float(np.sqrt(np.mean(diff ** 2)))
        denom = float(np.sqrt(np.sum(true_targets[:, k] ** 2)))
        rrmse_val = float(np.sqrt(np.sum(diff ** 2)) / denom) if denom > 1e-12 else np.nan
        rmse_row.append(rmse_val)
        rrmse_row.append(rrmse_val)
    per_traj_rmse.append(rmse_row)
    per_traj_rrmse.append(rrmse_row)

avg_rmse_base = np.mean(rmse_base_recursive, axis=0)
avg_rmse_target = np.mean(rmse_target_recursive, axis=0)

print("\n--- 18维基础状态递推RMSE ---")
for i, name in enumerate(BASE_NAMES):
    print(f"{name:10s}: {avg_rmse_base[i]:.6e}")

print("\n--- 三个耦合目标递推RMSE ---")
for i, name in enumerate(TARGET_NAMES):
    print(f"{name:10s}: {avg_rmse_target[i]:.6e}")

pd.DataFrame({"state": BASE_NAMES, "recursive_RMSE": avg_rmse_base}).to_csv(
    "recursive_base18_rmse_fullrange.csv", index=False)
pd.DataFrame({"target": TARGET_NAMES, "recursive_RMSE": avg_rmse_target}).to_csv(
    "recursive_target_rmse_fullrange.csv", index=False)

# ============================================================
# 18. 逐条测试轨迹 RMSE / RRMSE 统计
# ============================================================
per_traj_rmse = np.asarray(per_traj_rmse)
per_traj_rrmse = np.asarray(per_traj_rrmse)

per_traj_df = pd.DataFrame({
    "traj_idx": np.arange(n_test_traj),
    "Tf_initial": TEST_TF_VALUES,
    "Kappa_RMSE": per_traj_rmse[:, 0],
    "Yield_RMSE": per_traj_rmse[:, 1],
    "E_net_RMSE": per_traj_rmse[:, 2],
    "Kappa_RRMSE": per_traj_rrmse[:, 0],
    "Yield_RRMSE": per_traj_rrmse[:, 1],
    "E_net_RRMSE": per_traj_rrmse[:, 2],
})
per_traj_df.to_csv("per_trajectory_RMSE_fullrange.csv", index=False)

summary_rows = []
for k, name in enumerate(TARGET_NAMES):
    summary_rows.append({
        "target": name,
        "RMSE_mean": float(per_traj_rmse[:, k].mean()),
        "RMSE_std": float(per_traj_rmse[:, k].std(ddof=0)),
        "RMSE_min": float(per_traj_rmse[:, k].min()),
        "RMSE_max": float(per_traj_rmse[:, k].max()),
        "RRMSE_mean": float(per_traj_rrmse[:, k].mean()),
        "RRMSE_std": float(per_traj_rrmse[:, k].std(ddof=0)),
        "RRMSE_min": float(per_traj_rrmse[:, k].min()),
        "RRMSE_max": float(per_traj_rrmse[:, k].max()),
    })
pd.DataFrame(summary_rows).to_csv("RMSE_summary_fullrange.csv", index=False)

print("\n--- 逐轨迹 RMSE 汇总 ---")
print(pd.DataFrame(summary_rows).to_string(index=False, float_format=lambda v: f"{v:.6e}"))

# ============================================================
# 19. 保存递推预测明细
# ============================================================
recursive_df = pd.DataFrame()
for i, name in enumerate(BASE_NAMES):
    true_values = np.concatenate([x[:, i] for x in all_true_base])
    pred_values = np.concatenate([x[:, i] for x in all_pred_base])
    recursive_df[f"{name}_true"] = true_values
    recursive_df[f"{name}_pred"] = pred_values

for i, name in enumerate(TARGET_NAMES):
    true_values = np.concatenate([x[:, i] for x in all_true_targets])
    pred_values = np.concatenate([x[:, i] for x in all_pred_targets])
    recursive_df[f"{name}_true"] = true_values
    recursive_df[f"{name}_pred"] = pred_values

recursive_df.to_csv("recursive_predictions_fullrange.csv", index=False)

# ============================================================
# 20. 第一条测试轨迹：3 目标对比图
# ============================================================
traj_idx = 0
fig, axes = plt.subplots(3, 1, figsize=(12, 10))
for i, name in enumerate(TARGET_NAMES):
    axes[i].plot(all_true_targets[traj_idx][:, i], label=f"True {name}")
    axes[i].plot(all_pred_targets[traj_idx][:, i], "--", label=f"Predicted {name}")
    axes[i].set_ylabel(name)
    axes[i].legend(); axes[i].grid(True)
axes[-1].set_xlabel("Time step")
plt.suptitle(f"Recursive Prediction of Derived Targets (Tf0={TEST_TF_VALUES[0]:.3f} K)")
plt.tight_layout()
plt.savefig("three_targets_recursive_prediction_fullrange.png", dpi=150)
plt.close()

# ============================================================
# 21. 第一条测试轨迹：18 维状态对比图
# ============================================================
fig, axes = plt.subplots(6, 3, figsize=(14, 18))
for i, name in enumerate(BASE_NAMES):
    ax = axes.flatten()[i]
    ax.plot(all_true_base[traj_idx][:, i], label="True")
    ax.plot(all_pred_base[traj_idx][:, i], "--", label="Pred")
    ax.set_title(name); ax.grid(True)
    if i == 0:
        ax.legend()
plt.suptitle("Recursive Prediction of 18D Base States")
plt.tight_layout()
plt.savefig("base18_recursive_prediction_fullrange.png", dpi=150)
plt.close()

# ============================================================
# 22. RRMSE 随 Tf 分布散点图
# ============================================================
fig, axes = plt.subplots(3, 1, figsize=(12, 10))
for i, name in enumerate(TARGET_NAMES):
    ax = axes[i]
    ax.scatter(per_traj_df["Tf_initial"], per_traj_df[f"{name}_RRMSE"],
               s=8, alpha=0.6)
    ax.set_xlabel("Initial Tf (K)")
    ax.set_ylabel(f"{name} RRMSE")
    ax.set_title(f"{name} RRMSE vs Initial Tf (Full range)")
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("RRMSE_per_trajectory_fullrange.png", dpi=150)
plt.close()

# ============================================================
# 23. A / B / C 矩阵导出与验证
# ============================================================
A = model.A.detach().cpu().numpy()
B = model.B.detach().cpu().numpy()
print("\n================ Koopman 矩阵 ================")
print("A:", A.shape)
print("B:", B.shape)

np.save(f"A_matrix_fullrange_{LIFT_DIM}x{LIFT_DIM}.npy", A)
np.save(f"B_matrix_fullrange_{LIFT_DIM}x{CONTROL_DIM}.npy", B)
pd.DataFrame(A).to_csv(f"A_matrix_fullrange_{LIFT_DIM}x{LIFT_DIM}.csv", index=False, header=False)
pd.DataFrame(B).to_csv(f"B_matrix_fullrange_{LIFT_DIM}x{CONTROL_DIM}.csv", index=False, header=False)

print("\n计算等效线性解码矩阵 C...")
with torch.no_grad():
    Z_train = model.encoder(torch.tensor(X_train_norm, dtype=torch.float32, device=DEVICE)).cpu().numpy()
C = X_train_norm.T @ np.linalg.pinv(Z_train.T)
print("C shape:", C.shape)
np.save(f"C_matrix_fullrange_{BASE_DIM}x{LIFT_DIM}.npy", C)
pd.DataFrame(C).to_csv(f"C_matrix_fullrange_{BASE_DIM}x{LIFT_DIM}.csv", index=False, header=False)
pd.DataFrame({"output_state": BASE_NAMES, "dimension": np.arange(BASE_DIM)}).to_csv(
    "C_matrix_output_definition_fullrange.csv", index=False)

# A/B 一致性
with torch.no_grad():
    test_z = model.encoder(torch.tensor(X_test_norm[:1], dtype=torch.float32, device=DEVICE)).cpu().numpy()
test_u = U_test_norm[:1]
z_from_ab = test_z @ A.T + test_u @ B.T
with torch.no_grad():
    z_from_model = model.koopman_step(
        torch.tensor(test_z, dtype=torch.float32, device=DEVICE),
        torch.tensor(test_u, dtype=torch.float32, device=DEVICE)
    ).cpu().numpy()
ab_diff = float(np.max(np.abs(z_from_ab - z_from_model)))
print("A/B 一致性最大误差:", f"{ab_diff:.6e}")

# C 验证
X_recon_C = (C @ Z_train.T).T
rmse_C = float(np.sqrt(np.mean((X_recon_C - X_train_norm) ** 2)))
with torch.no_grad():
    X_recon_NN = model.decoder(torch.tensor(Z_train, dtype=torch.float32, device=DEVICE)).cpu().numpy()
rmse_decoder = float(np.sqrt(np.mean((X_recon_NN - X_train_norm) ** 2)))
print("等效线性C重构RMSE:", f"{rmse_C:.6e}")
print("神经网络Decoder重构RMSE:", f"{rmse_decoder:.6e}")

pd.DataFrame({
    "metric": ["C_linear_reconstruction_RMSE", "NN_decoder_reconstruction_RMSE", "A_B_consistency_max_diff"],
    "value": [rmse_C, rmse_decoder, ab_diff]
}).to_csv("decoder_C_validation_fullrange.csv", index=False)

# ============================================================
# 24. Encoder / Decoder 权重导出
# ============================================================
encoder_weights = []
for layer in model.encoder:
    if isinstance(layer, nn.Linear):
        encoder_weights.append(layer.weight.detach().cpu().numpy().T)
        encoder_weights.append(layer.bias.detach().cpu().numpy().reshape(-1, 1))
np.savez("encoder_weights_fullrange.npz", *encoder_weights)

decoder_weights = []
for layer in model.decoder:
    if isinstance(layer, nn.Linear):
        decoder_weights.append(layer.weight.detach().cpu().numpy().T)
        decoder_weights.append(layer.bias.detach().cpu().numpy().reshape(-1, 1))
np.savez("decoder_weights_fullrange.npz", *decoder_weights)

# ============================================================
# 25. 训练配置与架构信息
# ============================================================
training_config = {
    "mode": "full_range_410_430",
    "tf_range": [meta["tf_low"], meta["tf_high"]],
    "n_train_traj": meta["n_train_traj"],
    "n_val_traj": meta["n_val_traj"],
    "n_test_traj": meta["n_test_traj"],
    "base_dim": BASE_DIM, "extra_dim": EXTRA_DIM, "lift_dim": LIFT_DIM,
    "control_dim": CONTROL_DIM,
    "traj_len": TRAJ_LEN, "batch_size": BATCH_SIZE, "epochs": EPOCHS,
    "learning_rate": LR, "multi_step_R": R_STEP,
    "loss_weights": {"R": w_R, "L": w_L, "P": w_P, "LR": W_LR, "PR": W_PR},
    "device": str(DEVICE),
    "force_cpu": FORCE_CPU,
    "target_names": TARGET_NAMES,
    "base_names": BASE_NAMES,
    "best_val_loss": best_val_loss,
    "energy_formula": "E_net = E_steam - E_reaction",
}
with open("training_config_fullrange.json", "w", encoding="utf-8") as f:
    json.dump(training_config, f, ensure_ascii=False, indent=2)

architecture = {
    "input_dim": BASE_DIM,
    "encoder": ["Linear(18,128)", "ReLU", "Linear(128,128)", "ReLU", f"Linear(128,{LIFT_DIM})"],
    "koopman": {"A": f"{LIFT_DIM}x{LIFT_DIM}", "B": f"{LIFT_DIM}x{CONTROL_DIM}",
                "equation": "z(k+1)=A z(k)+B u(k)"},
    "decoder": [f"Linear({LIFT_DIM},128)", "ReLU", "Linear(128,128)", "ReLU", "Linear(128,18)"],
    "derived_targets": {
        "Kappa": "algebraic function of rho_s",
        "Yield": "algebraic function of rho_s",
        "E_net": "cumulative steam energy minus reaction heat, normalized by pulp mass",
    },
    "important_note": "C is an equivalent linear map from z to normalized 18D base state.",
}
with open("model_architecture_fullrange.json", "w", encoding="utf-8") as f:
    json.dump(architecture, f, ensure_ascii=False, indent=2)

# ============================================================
# 26. 最终汇总
# ============================================================
summary_df = pd.DataFrame({
    "quantity": [
        "BASE_DIM", "LIFT_DIM", "CONTROL_DIM",
        "A_rows", "A_cols", "B_rows", "B_cols", "C_rows", "C_cols",
        "best_val_loss",
        "Kappa_recon_RMSE", "Yield_recon_RMSE", "E_net_recon_RMSE",
        "Kappa_recursive_RMSE", "Yield_recursive_RMSE", "E_net_recursive_RMSE",
        "Kappa_RRMSE_mean", "Yield_RRMSE_mean", "E_net_RRMSE_mean",
    ],
    "value": [
        BASE_DIM, LIFT_DIM, CONTROL_DIM,
        A.shape[0], A.shape[1], B.shape[0], B.shape[1], C.shape[0], C.shape[1],
        best_val_loss,
        target_rmse[0], target_rmse[1], target_rmse[2],
        avg_rmse_target[0], avg_rmse_target[1], avg_rmse_target[2],
        float(per_traj_rrmse[:, 0].mean()),
        float(per_traj_rrmse[:, 1].mean()),
        float(per_traj_rrmse[:, 2].mean()),
    ]
})
summary_df.to_csv("final_results_summary_fullrange.csv", index=False)

print("\n所有训练、验证、矩阵、权重及目标重构结果已保存（后缀 _fullrange）。")
print("关键文件：")
print(f"  {best_model_path}")
print(f"  A_matrix_fullrange_{LIFT_DIM}x{LIFT_DIM}.npy / .csv")
print(f"  B_matrix_fullrange_{LIFT_DIM}x{CONTROL_DIM}.npy / .csv")
print(f"  C_matrix_fullrange_{BASE_DIM}x{LIFT_DIM}.npy / .csv")
print("  scaler_X_fullrange.pkl / scaler_U_fullrange.pkl / scalers_fullrange.mat")
print("  training_losses_details_fullrange.csv / training_loss_total_fullrange.png")
print("  training_loss_components_fullrange.png")
print("  base18_reconstruction_rmse_fullrange.csv")
print("  derived_targets_reconstruction_fullrange.csv / derived_target_rmse_fullrange.csv")
print("  recursive_base18_rmse_fullrange.csv / recursive_target_rmse_fullrange.csv")
print("  recursive_predictions_fullrange.csv")
print("  per_trajectory_RMSE_fullrange.csv / RMSE_summary_fullrange.csv")
print("  three_targets_recursive_prediction_fullrange.png / base18_recursive_prediction_fullrange.png")
print("  RRMSE_per_trajectory_fullrange.png")
print("  decoder_C_validation_fullrange.csv")
print("  encoder_weights_fullrange.npz / decoder_weights_fullrange.npz")
print("  training_config_fullrange.json / model_architecture_fullrange.json")
print("  final_results_summary_fullrange.csv")
print("=" * 78)
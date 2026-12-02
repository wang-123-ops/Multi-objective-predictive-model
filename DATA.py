import json
import numpy as np
import pandas as pd

print("=" * 78)
print("完整区间 410-430 K 数据生成（沿用区间泛化版物理模型）")
print("Tf ~ Uniform(410, 430)，1000 条轨迹，560/140/300 划分")
print("测试集第一条轨迹初始温度固定为 423 K（用于后续对比）")
print("=" * 78)

# ============================================================
# 0. 随机种子与全局维度
# ============================================================
SEED = 42
np.random.seed(SEED)

BASE_DIM = 18
TARGET_DIM = 3
TRAJ_LEN = 300

N_TRAJ_TOTAL = 1000
N_TRAIN_TRAJ = 560
N_VAL_TRAJ = 140
N_TEST_TRAJ = 300
assert N_TRAIN_TRAJ + N_VAL_TRAJ + N_TEST_TRAJ == N_TRAJ_TOTAL

TF_LOW = 410.0
TF_HIGH = 430.0
FIXED_TEST_FIRST_TF = 423.0   # ★ 测试集第一条轨迹固定为 423 K

# ============================================================
# 1. 物理参数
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

A1 = np.array([0.395, 1.46e11, 28.1, 7.08, 5830.0], dtype=np.float64)
A2 = np.array([12.5, 1.87, 125.0, 47.9, 3.23e16], dtype=np.float64)
E1 = np.array([29.3, 115.0, 34.7, 25.1, 73.3], dtype=np.float64)
E2 = np.array([31.4, 37.7, 41.9, 37.7, 167.0], dtype=np.float64)

STOICH_B = np.array([
    [0.1465,  0.1465,  0.395,  0.395,  0.395],
    [-0.1465, -0.1465, -0.395, -0.395, -0.395],
    [0.0195,  0.0195,  0.0,    0.0,    0.0],
    [-0.0195, -0.0195,  0.0,    0.0,    0.0],
    [-1.0,    -1.0,     0.0,    0.0,    0.0],
    [0.0,      0.0,    -1.0,   -1.0,   -1.0]
], dtype=np.float64)
assert STOICH_B.shape == (6, 5)

INITIAL_SOLID_TOTAL = 25.4 + 101.5 + 207.5 + 12.0 + 129.0 + 101.4

# ============================================================
# 2. 目标函数
# ============================================================
def compute_kappa_yield(rho_s):
    rho_s = np.asarray(rho_s, dtype=np.float64).reshape(-1)
    solid_sum = float(np.sum(rho_s))
    kappa = float((rho_s[0] + rho_s[1]) / (0.00153 * max(solid_sum, 1e-12)))
    current_solid_total = solid_sum + 101.4
    yield_value = float((current_solid_total / INITIAL_SOLID_TOTAL) * 100.0)
    return kappa, yield_value

# ============================================================
# 3. 单条轨迹模拟
# ============================================================
def simulate_trajectory(Tf_init, steps=TRAJ_LEN):
    Tc = 383.0
    rho_s = np.array([25.4, 101.5, 207.5, 12.0, 129.0], dtype=np.float64)
    rho_e = np.zeros(6, dtype=np.float64)
    rho_f = np.array([78.0, 0.0, 13.3, 0.0, 59.6, 59.6], dtype=np.float64)
    Tf = float(Tf_init)

    n_steps = steps + 1

    rho_s_history = np.zeros((n_steps, 5), dtype=np.float64)
    rho_e_history = np.zeros((n_steps, 6), dtype=np.float64)
    rho_f_history = np.zeros((n_steps, 6), dtype=np.float64)
    Tc_history = np.zeros(n_steps, dtype=np.float64)
    Tf_history = np.zeros(n_steps, dtype=np.float64)
    kappa_history = np.zeros(n_steps, dtype=np.float64)
    yield_history = np.zeros(n_steps, dtype=np.float64)
    E_net_history = np.zeros(n_steps, dtype=np.float64)

    E_steam = 0.0
    E_reaction = 0.0

    kappa, yield_value = compute_kappa_yield(rho_s)
    rho_s_history[0] = rho_s
    rho_e_history[0] = rho_e
    rho_f_history[0] = rho_f
    Tc_history[0] = Tc
    Tf_history[0] = Tf
    kappa_history[0] = kappa
    yield_history[0] = yield_value
    E_net_history[0] = 0.0

    for t_idx in range(steps):
        Tf_now = float(Tf)
        Tc_now = float(Tc)

        k1_calc = A1 * np.exp(-E1 / (0.008314 * max(Tc_now, 1e-8)))
        k2_calc = A2 * np.exp(-E2 / (0.008314 * max(Tc_now, 1e-8)))
        D = float(6.1321 * np.sqrt(max(Tc_now, 1e-8)) * np.exp(-4870.0 / (1.98 * max(Tc_now, 1e-8))))

        sqrt_e0 = float(np.sqrt(max(rho_e[0], 0.0)))
        sqrt_e2 = float(np.sqrt(max(rho_e[2], 0.0)))

        Rs = -0.9 * (k1_calc * rho_e[0] + k2_calc * sqrt_e0 * sqrt_e2) * rho_s
        Rs = np.asarray(Rs, dtype=np.float64).reshape(5)

        current_solid_total = float(np.sum(rho_s)) + 101.4
        current_pulp_mass = current_solid_total * Vc

        dE_steam = U_H * Vc * (Tf_now - Tc_now) * dt / (current_pulp_mass + 1e-6)
        E_steam += float(dE_steam)

        total_reaction_rate = float(np.sum(Rs))
        dE_reaction = -Delta_HR * total_reaction_rate * Vc * dt / (current_pulp_mass + 1e-6)
        E_reaction += float(dE_reaction)
        E_net = E_steam - E_reaction

        rho_s = rho_s + Rs * dt

        Re = (Vc / Ve) * (STOICH_B @ Rs)
        Re = np.asarray(Re, dtype=np.float64).reshape(6)

        rho_e = rho_e + (Re + D * (rho_f - rho_e)) * dt
        rho_f = rho_f + (D * phi * (1.0 - eta) * (rho_e - rho_f)) * dt

        dTc = (U_H * (Tf_now - Tc_now) + D * phi * DE + np.sum(Rs) * Delta_HR) * Vc / (cps * Ms + cpe * Me)
        dTf = (-U_H * (Tf_now - Tc_now) - D * phi * DE) * Vc / (cpf * Mf)

        Tc = float(Tc + dTc * dt)
        Tf = float(Tf + dTf * dt)

        next_idx = t_idx + 1
        rho_s_history[next_idx] = rho_s
        rho_e_history[next_idx] = rho_e
        rho_f_history[next_idx] = rho_f
        Tc_history[next_idx] = Tc
        Tf_history[next_idx] = Tf

        kappa, yield_value = compute_kappa_yield(rho_s)
        kappa_history[next_idx] = kappa
        yield_history[next_idx] = yield_value
        E_net_history[next_idx] = E_net

    base_history = np.vstack([
        rho_s_history.T,
        rho_e_history.T,
        rho_f_history.T,
        Tc_history.reshape(1, -1)
    ])
    target_history = np.vstack([
        kappa_history.reshape(1, -1),
        yield_history.reshape(1, -1),
        E_net_history.reshape(1, -1)
    ])
    U_history = Tf_history[0:steps].copy()
    return base_history, target_history, U_history

# ============================================================
# 4. 批量构造数据集
# ============================================================
def build_dataset(tf_inits, verbose_tag=""):
    X_parts, Y_parts, U_parts = [], [], []
    X_target_parts, Y_target_parts = [], []

    n_total = len(tf_inits)
    log_every = max(1, n_total // 10)

    for i, Tf_init in enumerate(tf_inits):
        base_h, target_h, U_h = simulate_trajectory(float(Tf_init), TRAJ_LEN)
        X_parts.append(base_h[:, 0:TRAJ_LEN].T)
        Y_parts.append(base_h[:, 1:TRAJ_LEN + 1].T)
        X_target_parts.append(target_h[:, 0:TRAJ_LEN].T)
        Y_target_parts.append(target_h[:, 1:TRAJ_LEN + 1].T)
        U_parts.append(U_h.reshape(-1, 1))

        if (i + 1) % log_every == 0 or (i + 1) == n_total:
            print(f"  {verbose_tag} 进度：{i + 1}/{n_total}")

    X = np.vstack(X_parts)
    Y = np.vstack(Y_parts)
    U = np.vstack(U_parts)
    X_target = np.vstack(X_target_parts)
    Y_target = np.vstack(Y_target_parts)
    return np.hstack([X, Y, X_target, Y_target, U])

# ============================================================
# 5. 均匀采样 Tf（测试集第一条固定为 423 K）
# ============================================================
rng = np.random.default_rng(SEED)

tf_train = rng.uniform(TF_LOW, TF_HIGH, size=N_TRAIN_TRAJ)
tf_val = rng.uniform(TF_LOW, TF_HIGH, size=N_VAL_TRAJ)
tf_test = rng.uniform(TF_LOW, TF_HIGH, size=N_TEST_TRAJ)

# ★ 修改点：测试集第一条轨迹初始温度固定为 423 K
#   只覆盖 tf_test[0]，训练集/验证集/测试集其余轨迹完全不变
tf_test[0] = FIXED_TEST_FIRST_TF

print(f"\n采样范围：Tf ∈ [{TF_LOW}, {TF_HIGH}] K")
print(f"训练：{N_TRAIN_TRAJ} 条 | 验证：{N_VAL_TRAJ} 条 | 测试：{N_TEST_TRAJ} 条")
print(f"测试集第一条轨迹初始 Tf = {tf_test[0]:.6f} K（已固定）")

# ============================================================
# 6. 生成训练/验证/测试数据
# ============================================================
print("\n生成训练数据...")
train_data = build_dataset(tf_train, "train")
print("训练数据形状:", train_data.shape)

print("生成验证数据...")
val_data = build_dataset(tf_val, "val")
print("验证数据形状:", val_data.shape)

print("生成测试数据...")
test_data = build_dataset(tf_test, "test")
print("测试数据形状:", test_data.shape)

# ============================================================
# 7. 保存
# ============================================================
pd.DataFrame(train_data).to_csv("train_data_fullrange.csv", index=False, header=False)
pd.DataFrame(val_data).to_csv("val_data_fullrange.csv", index=False, header=False)
pd.DataFrame(test_data).to_csv("test_data_fullrange.csv", index=False, header=False)

with open("data_metadata_fullrange.json", "w", encoding="utf-8") as f:
    json.dump({
        "tf_low": TF_LOW,
        "tf_high": TF_HIGH,
        "fixed_test_first_tf": FIXED_TEST_FIRST_TF,
        "traj_len": TRAJ_LEN,
        "n_train_traj": N_TRAIN_TRAJ,
        "n_val_traj": N_VAL_TRAJ,
        "n_test_traj": N_TEST_TRAJ,
        "n_total_traj": N_TRAJ_TOTAL,
        "columns": "X18 | Y18 | X_target3 | Y_target3 | U1 = 43",
        "targets": ["Kappa", "Yield", "E_net"],
        "test_tf_values": tf_test.tolist(),
        "train_tf_values": tf_train.tolist(),
        "val_tf_values": tf_val.tolist(),
    }, f, ensure_ascii=False, indent=2)

print("\n文件保存完成：")
print("  train_data_fullrange.csv")
print("  val_data_fullrange.csv")
print("  test_data_fullrange.csv")
print("  data_metadata_fullrange.json")
print("=" * 78)
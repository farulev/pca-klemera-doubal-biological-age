
import os, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV, LinearRegression
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

PROC_DIR = r"F:\HUMAN LONGEVITY COMPLETED\data\processed"
RES_DIR  = r"F:\HUMAN LONGEVITY COMPLETED\results"
FIG_DIR  = r"F:\HUMAN LONGEVITY COMPLETED\figures"
os.makedirs(FIG_DIR, exist_ok=True)

# ------------------------------------------------------------------
# 1. EpiDISH RPC Sensitivity Check on GSE87571
# ------------------------------------------------------------------
meta40 = pd.read_csv(os.path.join(PROC_DIR, "gse40279_meta_aligned.csv"))
age40  = meta40["age"].to_numpy(dtype=np.float64)
meta87 = pd.read_csv(os.path.join(PROC_DIR, "gse87571_meta_aligned.csv"))
age87  = meta87["age"].to_numpy(dtype=np.float64)
stats40 = pd.read_csv(os.path.join(PROC_DIR, "gse40279_probe_stats.csv"))
idx50   = np.load(os.path.join(PROC_DIR, "top50k_probe_idx.npy"))

mm40 = np.memmap(os.path.join(PROC_DIR, "gse40279_all_beta.dat"), dtype=np.float32, mode="r", shape=(len(stats40), len(age40)))
X40 = np.array(mm40[idx50, :].T, dtype=np.float64)
del mm40
X87 = np.vstack([
    np.load(os.path.join(PROC_DIR, "gse87571_top50k_part1.npy")),
    np.load(os.path.join(PROC_DIR, "gse87571_top50k_part2.npy")),
]).T.astype(np.float64)
tr_means = X40.mean(axis=0)
r_na, c_na = np.where(np.isnan(X87))
X87[r_na, c_na] = tr_means[c_na]

cells40_rpc = pd.read_csv(os.path.join(PROC_DIR, "gse40279_cells_epidish_rpc.csv"), index_col=0).loc[meta40["sample_id"]]
cells87_rpc = pd.read_csv(os.path.join(PROC_DIR, "gse87571_cells_epidish_rpc.csv"), index_col=0).loc[meta87["sample_id"]]
C40_rpc = cells40_rpc[["B", "NK", "CD4T", "CD8T", "Mono", "Neutro"]].to_numpy(dtype=np.float64)
C87_rpc = cells87_rpc[["B", "NK", "CD4T", "CD8T", "Mono", "Neutro"]].to_numpy(dtype=np.float64)

c_m = C40_rpc.mean(axis=0, keepdims=True)
Cc40, Cc87 = C40_rpc - c_m, C87_rpc - c_m
B_rpc = np.linalg.solve(Cc40.T @ Cc40 + 1e-8 * np.eye(6), Cc40.T @ (X40 - X40.mean(axis=0, keepdims=True)))
X40_rpc = X40 - Cc40 @ B_rpc
X87_rpc = X87 - Cc87 @ B_rpc
mu = X40_rpc.mean(axis=0, keepdims=True)
pca_rpc = PCA(n_components=250, svd_solver="randomized", random_state=42)
Z40 = pca_rpc.fit_transform(X40_rpc - mu)
Z87 = pca_rpc.transform(X87_rpc - mu)

# Fit PC-Ridge, PC-OLS top50, PC-KDM BA_E top50 on RPC-adjusted
def fit_kdm_bae(Z_tr, y_tr, top_k=50):
    n, p = Z_tr.shape
    yc = y_tr - y_tr.mean()
    yvar = np.sum(yc**2)
    ks = np.zeros(p); qs = np.zeros(p); s2s = np.zeros(p); rs = np.zeros(p)
    for j in range(p):
        xj = Z_tr[:, j]; xc = xj - xj.mean()
        k = np.dot(xc, yc) / yvar
        q = xj.mean() - k * y_tr.mean()
        s2 = np.sum((xj - (q + k * y_tr))**2) / (n - 2)
        r = np.dot(xc, yc) / (np.sqrt(np.dot(xc, xc) * yvar) + 1e-12)
        ks[j], qs[j], s2s[j], rs[j] = k, q, max(s2, 1e-12), r
    sel = np.argsort(np.abs(rs))[::-1][:top_k]
    return sel, ks[sel], qs[sel], s2s[sel]

def eval_short(y, yp):
    r = float(pearsonr(y, yp)[0])
    mae = float(np.mean(np.abs(y - yp)))
    rmse = float(np.sqrt(np.mean((y - yp)**2)))
    r2 = float(1 - np.sum((y - yp)**2)/np.sum((y - y.mean())**2))
    sl = float(np.polyfit(y, yp, 1)[0])
    return dict(r=r, MAE=mae, RMSE=rmse, R2=r2, slope=sl)

rpc_rows = []
p_ridge = RidgeCV(alphas=np.logspace(-1, 5, 25)).fit(Z40, age40).predict(Z87)
rpc_rows.append({"deconv": "EpiDISH_RPC", "model": "PC_Ridge", **eval_short(age87, p_ridge)})
for K in [30, 50, 100]:
    sel, k, q, s2 = fit_kdm_bae(Z40, age40, top_k=K)
    p_kdm = np.sum((Z87[:, sel] - q) * (k / s2), axis=1) / np.sum(k**2 / s2)
    p_ols = LinearRegression().fit(Z40[:, sel], age40).predict(Z87[:, sel])
    rpc_rows.append({"deconv": "EpiDISH_RPC", "model": f"PC_KDM_BAE_top{K}", **eval_short(age87, p_kdm)})
    rpc_rows.append({"deconv": "EpiDISH_RPC", "model": f"PC_OLS_top{K}", **eval_short(age87, p_ols)})

rpc_df = pd.DataFrame(rpc_rows)
rpc_df.to_csv(os.path.join(RES_DIR, "rpc_sensitivity_gse87571.csv"), index=False)
print("=== EPIDISH RPC CELL-ADJUSTMENT SENSITIVITY (GSE87571) ===")
print(rpc_df.to_string(index=False))

# ------------------------------------------------------------------
# 2. Generate 6 Publication-Quality Scientific Figures (Russian labels)
# ------------------------------------------------------------------
cv_df   = pd.read_csv(os.path.join(RES_DIR, "gse40279_5fold_cv_summary.csv"))
ext_df  = pd.read_csv(os.path.join(RES_DIR, "gse87571_external_summary.csv"))
sw_df   = pd.read_csv(os.path.join(RES_DIR, "kdm_pca_k_sweep.csv"))
nr_df   = pd.read_csv(os.path.join(RES_DIR, "noise_robustness_summary.csv"))
dec_df  = pd.read_csv(os.path.join(RES_DIR, "cell_deconvolution_summary.csv"))
preds   = pd.read_csv(os.path.join(RES_DIR, "gse87571_predictions.csv"))
ev_un   = np.load(os.path.join(RES_DIR, "pca_explained_variance_ratio_unadj.npy"))
ev_ca   = np.load(os.path.join(RES_DIR, "pca_explained_variance_ratio_celladj.npy"))

# --- FIG 1: Cell Deconvolution (Houseman CP vs EpiDISH RPC & Age Correlation) ---
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=300)
cts = dec_df["cell_type"].tolist()
x = np.arange(len(cts))
w = 0.27
axes[0].bar(x - w, dec_df["gse40279_mean_CP"], w, label="GSE40279 (Houseman CP)", color="#2b5c8f")
axes[0].bar(x,     dec_df["gse87571_mean_CP"], w, label="GSE87571 (Houseman CP)", color="#5b9bd5")
axes[0].bar(x + w, dec_df["gse87571_mean_RPC"], w, label="GSE87571 (EpiDISH RPC)", color="#ed7d31")
axes[0].set_xticks(x); axes[0].set_xticklabels(cts)
axes[0].set_ylabel("Средняя доля клеток крови")
axes[0].set_title("А. Клеточный состав крови (326/333 CpG EpiDISH)")
axes[0].legend(fontsize=8.5)
axes[0].grid(axis="y", alpha=0.3)

axes[1].bar(x - 0.18, dec_df["gse40279_r_age"], 0.35, label="GSE40279 (n=656)", color="#2b5c8f")
axes[1].bar(x + 0.18, dec_df["gse87571_r_age"], 0.35, label="GSE87571 (n=729)", color="#ed7d31")
axes[1].axhline(0, color="black", lw=0.8)
axes[1].set_xticks(x); axes[1].set_xticklabels(cts)
axes[1].set_ylabel("Корреляция Пирсона r с возрастом")
axes[1].set_title("Б. Связь долей лейкоцитов с возрастом (иммуностарение)")
axes[1].legend(fontsize=8.5)
axes[1].grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig1_cell_deconvolution_cp_vs_rpc.png"), dpi=300)
plt.close(fig)

# --- FIG 2: External Validation Scatter Panel (GSE87571, n=729) ---
panels = [
    ("Horvath_2013", "Horvath (2013), 353 CpG", "#4c72b0"),
    ("Hannum_2013", "Hannum (2013), 71 CpG", "#55a868"),
    ("unadjusted_CpG_ElasticNet", "CpG ElasticNet (обучен на GSE40279)", "#8172b3"),
    ("unadjusted_PC_Ridge", "PC-Ridge (250 PC, без корр.)", "#c44e52"),
    ("unadjusted_PC_KDM_BAE_top30", "PCA + KDM BA_E (top 30 PC, без корр.)", "#dd8452"),
    ("cell_adjusted_PC_KDM_BAE_top50", "PCA + KDM BA_E (top 50 PC, корр. клеток)", "#1b9e77"),
]
fig, axes = plt.subplots(2, 3, figsize=(14, 8.8), dpi=300)
y_true = preds["age"].to_numpy()
for ax, (col, title, color) in zip(axes.flat, panels):
    yp = preds[col].to_numpy()
    r = pearsonr(y_true, yp)[0]
    mae = np.mean(np.abs(y_true - yp))
    r2 = 1 - np.sum((y_true - yp)**2)/np.sum((y_true - y_true.mean())**2)
    sl, ic = np.polyfit(y_true, yp, 1)
    ax.scatter(y_true, yp, s=12, alpha=0.45, color=color, edgecolors="none")
    xs = np.linspace(10, 100, 100)
    ax.plot(xs, xs, "k--", lw=1.1, label="Идеал (y = x)")
    ax.plot(xs, sl * xs + ic, color="black", lw=1.5, label=f"Тренд (наклон={sl:.2f})")
    ax.set_xlim(10, 100); ax.set_ylim(10, 105)
    ax.set_title(title, fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Хронологический возраст (лет)")
    ax.set_ylabel("Оценка биовозраста (лет)")
    ax.text(0.04, 0.94, f"r = {r:.3f}\nMAE = {mae:.2f} г.\nR2 = {r2:.3f}\nНаклон = {sl:.2f}",
            transform=ax.transAxes, va="top", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", alpha=0.9))
    ax.grid(alpha=0.25)
fig.suptitle("Независимая внешняя валидация на GSE87571 (n = 729, 14-94 года)", fontsize=13, fontweight="bold", y=0.99)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(os.path.join(FIG_DIR, "fig2_external_scatter_comparison.png"), dpi=300)
plt.close(fig)

# --- FIG 3: Signature Discovery - KDM BA_E vs OLS across K + s_BA^2 Degeneracy ---
sw_u = sw_df[sw_df["mode"] == "unadjusted"]
sw_c = sw_df[sw_df["mode"] == "cell_adjusted"]
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), dpi=300)

axes[0].plot(sw_u["K"], sw_u["KDM_BAE_MAE"], "o-", color="#d95f02", lw=2, label="PCA+KDM BA_E (без корр.)")
axes[0].plot(sw_u["K"], sw_u["OLS_K_MAE"],   "s--", color="#7570b3", lw=1.8, label="PC-OLS (без корр.)")
axes[0].plot(sw_c["K"], sw_c["KDM_BAE_MAE"], "o-", color="#1b9e77", lw=2, label="PCA+KDM BA_E (корр. клеток)")
axes[0].plot(sw_c["K"], sw_c["OLS_K_MAE"],   "s--", color="#e7298a", lw=1.8, label="PC-OLS (корр. клеток)")
axes[0].set_xlabel("Число возрастных PC-компонент (K)")
axes[0].set_ylabel("Внешняя ошибка MAE на GSE87571 (лет)")
axes[0].set_title("А. Внешняя точность: KDM BA_E vs PC-OLS")
axes[0].legend(fontsize=8)
axes[0].grid(alpha=0.3)

axes[1].plot(sw_u["K"], sw_u["KDM_BAE_slope"], "o-", color="#d95f02", lw=2, label="PCA+KDM BA_E (без корр.)")
axes[1].plot(sw_u["K"], sw_u["OLS_K_slope"],   "s--", color="#7570b3", lw=1.8, label="PC-OLS (без корр.)")
axes[1].plot(sw_c["K"], sw_c["KDM_BAE_slope"], "o-", color="#1b9e77", lw=2, label="PCA+KDM BA_E (корр. клеток)")
axes[1].plot(sw_c["K"], sw_c["OLS_K_slope"],   "s--", color="#e7298a", lw=1.8, label="PC-OLS (корр. клеток)")
axes[1].axhline(1.0, color="black", ls=":", lw=1.2, label="Идеальный наклон (1.0)")
axes[1].set_xlabel("Число возрастных PC-компонент (K)")
axes[1].set_ylabel("Калибровочный наклон (BA vs CA)")
axes[1].set_title("Б. Отсутствие сжатия к среднему у KDM BA_E")
axes[1].legend(fontsize=8)
axes[1].grid(alpha=0.3)

axes[2].plot(sw_u["K"], sw_u["s_ba2_raw"], "o-", color="#d95f02", lw=2, label="s_BA^2 (без корр.)")
axes[2].plot(sw_c["K"], sw_c["s_ba2_raw"], "o-", color="#1b9e77", lw=2, label="s_BA^2 (корр. клеток)")
axes[2].axhline(0, color="red", ls="--", lw=1.3, label="Граница вырождения (s_BA^2 = 0)")
axes[2].set_xlabel("Число возрастных PC-компонент (K)")
axes[2].set_ylabel("Оценка s_BA^2 (Klemera-Doubal, ур. 26)")
axes[2].set_title("В. Почему вырождается KDM BA_EC (s_BA^2 < 0)")
axes[2].legend(fontsize=8)
axes[2].grid(alpha=0.3)

fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig3_kdm_vs_ols_k_sweep.png"), dpi=300)
plt.close(fig)

# --- FIG 4: Technical Noise Robustness ---
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=300)
plot_models = [
    ("published", "Horvath_2013", "Horvath (2013)", "#4c72b0", "o-"),
    ("published", "Hannum_2013", "Hannum (2013)", "#55a868", "s-"),
    ("unadjusted", "CpG_ElasticNet", "CpG ElasticNet", "#8172b3", "^-"),
    ("unadjusted", "PC_Ridge", "PC-Ridge (250 PC)", "#c44e52", "D--"),
    ("unadjusted", "PC_KDM_BAE_top30", "PCA+KDM BA_E (top 30 PC)", "#dd8452", "o-"),
    ("cell_adjusted", "PC_KDM_BAE_top50", "PCA+KDM BA_E (top 50, корр.)", "#1b9e77", "v-"),
]
for mode, mname, lbl, col, sty in plot_models:
    sub = nr_df[(nr_df["mode"] == mode) & (nr_df["model"] == mname)].sort_values("noise_sd")
    axes[0].plot(sub["noise_sd"], sub["replicate_SD_years"], sty, color=col, lw=2, label=lbl)
    axes[1].plot(sub["noise_sd"], sub["ICC"], sty, color=col, lw=2, label=lbl)

axes[0].set_xlabel("Уровень технического шума beta-значений (SD)")
axes[0].set_ylabel("Разброс между тех. повторами SD (лет)")
axes[0].set_title("А. Ошибка воспроизводимости при шуме Illumina 450K")
axes[0].legend(fontsize=8.5)
axes[0].grid(alpha=0.3)

axes[1].set_xlabel("Уровень технического шума beta-значений (SD)")
axes[1].set_ylabel("Внутриклассовая корреляция (ICC)")
axes[1].set_title("Б. Надежность (ICC) при техническом шуме")
axes[1].set_ylim(0.87, 1.005)
axes[1].legend(fontsize=8.5)
axes[1].grid(alpha=0.3)

fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig4_noise_robustness.png"), dpi=300)
plt.close(fig)

# --- FIG 5: Internal 5-Fold CV (GSE40279) vs External Validation (GSE87571) ---
comp_models = [
    ("published", "Horvath_2013", "Horvath 2013"),
    ("unadjusted", "CpG_ElasticNet", "CpG ElasticNet"),
    ("unadjusted", "PC_Ridge", "PC-Ridge (сыр.)"),
    ("unadjusted", "PC_ElasticNet", "PC-ElasticNet (сыр.)"),
    ("unadjusted", "PC_KDM_BAE_top30", "PCA+KDM BA_E (сыр.)"),
    ("cell_adjusted", "PC_Ridge", "PC-Ridge (корр.)"),
    ("cell_adjusted", "PC_KDM_BAE_top50", "PCA+KDM BA_E (корр.)"),
]
cv_maes, ext_maes, labels = [], [], []
for mode, mname, lbl in comp_models:
    c_val = cv_df[(cv_df["mode"] == mode) & (cv_df["model"] == mname)]["MAE"].values[0]
    e_val = ext_df[(ext_df["mode"] == mode) & (ext_df["model"] == mname)]["MAE"].values[0]
    cv_maes.append(c_val); ext_maes.append(e_val); labels.append(lbl)

fig, ax = plt.subplots(figsize=(11, 5.0), dpi=300)
x = np.arange(len(labels))
ax.bar(x - 0.19, cv_maes, 0.36, label="Внутренняя 5-fold CV (GSE40279, n=656)", color="#4c72b0")
ax.bar(x + 0.19, ext_maes, 0.36, label="Внешняя валидация (GSE87571, n=729)", color="#dd8452")
for i in range(len(labels)):
    ax.text(x[i] - 0.19, cv_maes[i] + 0.25, f"{cv_maes[i]:.1f}", ha="center", fontsize=8.5)
    ax.text(x[i] + 0.19, ext_maes[i] + 0.25, f"{ext_maes[i]:.1f}", ha="center", fontsize=8.5)
ax.set_xticks(x); ax.set_xticklabels(labels, rotation=18, ha="right")
ax.set_ylabel("MAE (лет)")
ax.set_title("Внутренняя кросс-валидация vs независимая внешняя валидация (сдвиг домена)")
ax.legend()
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig5_cv_vs_external_bar.png"), dpi=300)
plt.close(fig)

# --- FIG 6: PCA Cumulative Variance Explained ---
fig, ax = plt.subplots(figsize=(8.5, 4.5), dpi=300)
ks = np.arange(1, len(ev_un) + 1)
ax.plot(ks, np.cumsum(ev_un) * 100, color="#2b5c8f", lw=2.2, label="Без коррекции клеток (50 000 CpG)")
ax.plot(ks, np.cumsum(ev_ca) * 100, color="#1b9e77", lw=2.2, label="После коррекции клеток Houseman CP")
ax.axvline(30, color="#dd8452", ls="--", lw=1.2, label="K = 30 PC")
ax.axvline(50, color="#c44e52", ls=":", lw=1.2, label="K = 50 PC")
ax.set_xlabel("Число главных компонент (PC)")
ax.set_ylabel("Накопленная объясненная дисперсия (%)")
ax.set_title("Спектр дисперсии PCA на данных метилирования GSE40279")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig6_pca_variance.png"), dpi=300)
plt.close(fig)

print("Generated all 6 figures in", FIG_DIR)

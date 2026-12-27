
import os, time
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import pearsonr, spearmanr

OUT_DIR = r"F:\HUMAN LONGEVITY COMPLETED\data\processed"
RES_DIR = r"F:\HUMAN LONGEVITY COMPLETED\results"
os.makedirs(RES_DIR, exist_ok=True)

meta = pd.read_csv(os.path.join(OUT_DIR, "gse40279_meta_aligned.csv"))
ages = meta["age"].to_numpy(dtype=np.float64)
sp_probes = pd.read_csv(os.path.join(OUT_DIR, "gse40279_special_probes.csv"))["probe"].tolist()
sp_beta = np.load(os.path.join(OUT_DIR, "gse40279_special_beta.npy"))
sp_df = pd.DataFrame(sp_beta, index=sp_probes, columns=meta["sample_id"])

# Load official EpiDISH reference (333 CpGs x 7 cell types)
ref = pd.read_csv(r"F:\HUMAN LONGEVITY COMPLETED\data\refs\centDHSbloodDMC.csv", index_col=0)
common_ep = [p for p in ref.index if p in sp_df.index]
X = ref.loc[common_ep].to_numpy(dtype=np.float64)  # (m, 7)
Y = sp_df.loc[common_ep].to_numpy(dtype=np.float64)  # (m, n)
cell_types = list(ref.columns)
print(f"EpiDISH overlap in GSE40279: {len(common_ep)}/{len(ref)} probes, cell types={cell_types}")

# Method A: Houseman (2012) Constrained Projection (CP) via exact QP: min ||Xw - y||^2 s.t. w >= 0, sum(w) <= 1
def houseman_cp(X, Y):
    n = Y.shape[1]
    k = X.shape[1]
    XtX = X.T @ X
    W = np.zeros((n, k), dtype=np.float64)
    bounds = [(0.0, 1.0)] * k
    cons = [{"type": "ineq", "fun": lambda w: 1.0 - np.sum(w)}]
    w0 = np.full(k, 1.0 / k)
    for i in range(n):
        Xty = X.T @ Y[:, i]
        res = minimize(
            lambda w: 0.5 * w @ XtX @ w - Xty @ w,
            w0,
            jac=lambda w: XtX @ w - Xty,
            method="SLSQP",
            bounds=bounds,
            constraints=cons,
            options={"ftol": 1e-12, "maxiter": 200},
        )
        W[i] = np.clip(res.x, 0.0, 1.0)
    return W

# Method B: EpiDISH (Teschendorff et al., 2017) Robust Partial Correlations (RPC) via Huber M-estimation IRLS (matching MASS::rlm)
def epidish_rpc(X, Y, k_huber=1.345, max_iter=50, tol=1e-6):
    n = Y.shape[1]
    p = X.shape[1]
    # Add intercept just like EpiDISH::epidish(..., method='RPC') -> MASS::rlm(y ~ ref)
    X_int = np.column_stack([np.ones(X.shape[0]), X])
    W = np.zeros((n, p), dtype=np.float64)
    for i in range(n):
        y = Y[:, i]
        # OLS init
        beta, *_ = np.linalg.lstsq(X_int, y, rcond=None)
        for _ in range(max_iter):
            resid = y - X_int @ beta
            mad = np.median(np.abs(resid - np.median(resid))) / 0.67448975
            scale = max(mad, 1e-6)
            u = np.abs(resid) / (k_huber * scale)
            weights = np.where(u <= 1.0, 1.0, 1.0 / u)
            Xw = X_int * weights[:, None]
            beta_new = np.linalg.lstsq(Xw, y * weights, rcond=None)[0]
            if np.max(np.abs(beta_new - beta)) < tol:
                beta = beta_new
                break
            beta = beta_new
        w = np.clip(beta[1:], 0.0, None)
        s = w.sum()
        W[i] = w / s if s > 0 else np.full(p, 1.0 / p)
    return W

t0 = time.time()
W_cp = houseman_cp(X, Y)
W_rpc = epidish_rpc(X, Y)
print(f"Deconvolution done in {time.time()-t0:.2f}s")

df_cp = pd.DataFrame(W_cp, columns=cell_types, index=meta["sample_id"])
df_rpc = pd.DataFrame(W_rpc, columns=cell_types, index=meta["sample_id"])
df_cp.to_csv(os.path.join(OUT_DIR, "gse40279_cells_houseman_cp.csv"))
df_rpc.to_csv(os.path.join(OUT_DIR, "gse40279_cells_epidish_rpc.csv"))

print("\n=== CELL FRACTION COMPARISON (CP vs RPC) & CORRELATION WITH AGE (GSE40279) ===")
for ct in cell_types:
    r_cp_rpc = pearsonr(df_cp[ct], df_rpc[ct])[0]
    r_age_cp = pearsonr(df_cp[ct], ages)[0]
    r_age_rpc = pearsonr(df_rpc[ct], ages)[0]
    print(f"  {ct:7s}: mean_CP={df_cp[ct].mean():.3f}, mean_RPC={df_rpc[ct].mean():.3f}, r(CP,RPC)={r_cp_rpc:.4f}, r(CP,age)={r_age_cp:+.3f}, r(RPC,age)={r_age_rpc:+.3f}")

# Baseline Clock 1: Horvath (2013) 353-CpG Multi-Tissue Clock
horvath = pd.read_csv(r"F:\HUMAN LONGEVITY COMPLETED\data\refs\Horvath1.csv").set_index("CpGmarker")["CoefficientTraining"]
hv_common = [p for p in horvath.index if p in sp_df.index]
# Standard Horvath 2013 intercept = 0.695507258, adult.age = 20
hv_lin = 0.695507258 + sp_df.loc[hv_common].T.to_numpy() @ horvath.loc[hv_common].to_numpy()
hv_age = np.where(hv_lin <= 0, 21.0 * np.exp(hv_lin) - 1.0, 21.0 * hv_lin + 20.0)

# Baseline Clock 2: Hannum (2013) 71-CpG Whole-Blood Clock (note: trained on GSE40279!)
hannum = pd.read_csv(r"F:\HUMAN LONGEVITY COMPLETED\data\refs\Hannum.csv").set_index("CpGmarker")["CoefficientTraining"]
hn_common = [p for p in hannum.index if p in sp_df.index]
hn_age = sp_df.loc[hn_common].T.to_numpy() @ hannum.loc[hn_common].to_numpy()

def metrics(y_true, y_pred):
    r = pearsonr(y_true, y_pred)[0]
    rho = spearmanr(y_true, y_pred)[0]
    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    r2 = 1.0 - ss_res / ss_tot
    return f"r={r:.4f}, rho={rho:.4f}, MAE={mae:.2f}y, RMSE={rmse:.2f}y, R2={r2:.4f}"

print(f"\n=== BASELINE CLOCKS ON GSE40279 (n={len(ages)}) ===")
print(f"  Horvath 2013 ({len(hv_common)}/353 CpGs): {metrics(ages, hv_age)}")
print(f"  Hannum  2013 ({len(hn_common)}/71  CpGs, in-sample): {metrics(ages, hn_age)}")

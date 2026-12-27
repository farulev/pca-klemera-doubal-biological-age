
import os, time, json, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import pearsonr, spearmanr, ttest_ind
from sklearn.model_selection import KFold
from sklearn.linear_model import RidgeCV, ElasticNetCV, LinearRegression
from sklearn.decomposition import PCA

t0 = time.time()
PROC_DIR = r"F:\HUMAN LONGEVITY COMPLETED\data\processed"
REF_DIR  = r"F:\HUMAN LONGEVITY COMPLETED\data\refs"
RES_DIR  = r"F:\HUMAN LONGEVITY COMPLETED\results"
os.makedirs(RES_DIR, exist_ok=True)

# ------------------------------------------------------------------
# 1. Load metadata & matrices (GSE40279 train, GSE87571 external)
# ------------------------------------------------------------------
meta40 = pd.read_csv(os.path.join(PROC_DIR, "gse40279_meta_aligned.csv"))
age40  = meta40["age"].to_numpy(dtype=np.float64)
n40    = len(age40)

meta87 = pd.read_csv(os.path.join(PROC_DIR, "gse87571_meta_aligned.csv"))
age87  = meta87["age"].to_numpy(dtype=np.float64)
n87    = len(age87)

stats40 = pd.read_csv(os.path.join(PROC_DIR, "gse40279_probe_stats.csv"))
idx50   = np.load(os.path.join(PROC_DIR, "top50k_probe_idx.npy"))

# Load GSE40279 top50k (n40, 50000)
mm40 = np.memmap(os.path.join(PROC_DIR, "gse40279_all_beta.dat"), dtype=np.float32, mode="r", shape=(len(stats40), n40))
X40_raw = np.array(mm40[idx50, :].T, dtype=np.float64)
del mm40

# Load GSE87571 top50k (n87, 50000) and impute rare NAs (0.40%) STRICTLY with GSE40279 training probe means (zero leakage!)
p1 = np.load(os.path.join(PROC_DIR, "gse87571_top50k_part1.npy"))
p2 = np.load(os.path.join(PROC_DIR, "gse87571_top50k_part2.npy"))
X87_raw = np.vstack([p1, p2]).T.astype(np.float64)
del p1, p2
train_means = X40_raw.mean(axis=0)
na_mask_87 = np.isnan(X87_raw)
if na_mask_87.any():
    rows_na, cols_na = np.where(na_mask_87)
    X87_raw[rows_na, cols_na] = train_means[cols_na]

print(f"Loaded X40={X40_raw.shape}, X87={X87_raw.shape} (imputed {int(na_mask_87.sum())} NAs in GSE87571 with train means) in {time.time()-t0:.1f}s", flush=True)

# ------------------------------------------------------------------
# 2. Deconvolution (Houseman CP & EpiDISH RPC) on GSE87571 + load GSE40279
# ------------------------------------------------------------------
sp_probes = pd.read_csv(os.path.join(PROC_DIR, "gse40279_special_probes.csv"))["probe"].tolist()
sp40 = pd.DataFrame(np.load(os.path.join(PROC_DIR, "gse40279_special_beta.npy")), index=sp_probes, columns=meta40["sample_id"])
sp87_arr = np.load(os.path.join(PROC_DIR, "gse87571_special_beta.npy")).astype(np.float64)
# Impute any rare NA in GSE87571 special probes with GSE40279 training mean
sp40_means = sp40.mean(axis=1).to_numpy()
for ri in range(sp87_arr.shape[0]):
    m_na = np.isnan(sp87_arr[ri])
    if m_na.any():
        sp87_arr[ri, m_na] = sp40_means[ri]
sp87 = pd.DataFrame(sp87_arr, index=sp_probes, columns=meta87["sample_id"])

ref_ep = pd.read_csv(os.path.join(REF_DIR, "centDHSbloodDMC.csv"), index_col=0)
common_ep = [p for p in ref_ep.index if p in sp87.index]
X_ep = ref_ep.loc[common_ep].to_numpy(dtype=np.float64)
cell_types = list(ref_ep.columns)

def houseman_cp(X, Y):
    n, k = Y.shape[1], X.shape[1]
    XtX = X.T @ X
    W = np.zeros((n, k), dtype=np.float64)
    bounds = [(0.0, 1.0)] * k
    cons = [{"type": "ineq", "fun": lambda w: 1.0 - np.sum(w)}]
    w0 = np.full(k, 1.0 / k)
    for i in range(n):
        Xty = X.T @ Y[:, i]
        res = minimize(lambda w: 0.5 * w @ XtX @ w - Xty @ w, w0, jac=lambda w: XtX @ w - Xty,
                       method="SLSQP", bounds=bounds, constraints=cons, options={"ftol": 1e-12, "maxiter": 200})
        W[i] = np.clip(res.x, 0.0, 1.0)
    return W

def epidish_rpc(X, Y, k_huber=1.345, max_iter=50, tol=1e-6):
    n, p = Y.shape[1], X.shape[1]
    X_int = np.column_stack([np.ones(X.shape[0]), X])
    W = np.zeros((n, p), dtype=np.float64)
    for i in range(n):
        y = Y[:, i]
        beta = np.linalg.lstsq(X_int, y, rcond=None)[0]
        for _ in range(max_iter):
            resid = y - X_int @ beta
            mad = np.median(np.abs(resid - np.median(resid))) / 0.67448975
            u = np.abs(resid) / (k_huber * max(mad, 1e-6))
            weights = np.where(u <= 1.0, 1.0, 1.0 / u)
            beta_new = np.linalg.lstsq(X_int * weights[:, None], y * weights, rcond=None)[0]
            if np.max(np.abs(beta_new - beta)) < tol:
                beta = beta_new
                break
            beta = beta_new
        w = np.clip(beta[1:], 0.0, None)
        s = w.sum()
        W[i] = w / s if s > 0 else np.full(p, 1.0 / p)
    return W

cells40_cp  = pd.read_csv(os.path.join(PROC_DIR, "gse40279_cells_houseman_cp.csv"), index_col=0).loc[meta40["sample_id"]]
cells40_rpc = pd.read_csv(os.path.join(PROC_DIR, "gse40279_cells_epidish_rpc.csv"), index_col=0).loc[meta40["sample_id"]]

Y_ep87 = sp87.loc[common_ep].to_numpy(dtype=np.float64)
cells87_cp  = pd.DataFrame(houseman_cp(X_ep, Y_ep87), columns=cell_types, index=meta87["sample_id"])
cells87_rpc = pd.DataFrame(epidish_rpc(X_ep, Y_ep87), columns=cell_types, index=meta87["sample_id"])
cells87_cp.to_csv(os.path.join(PROC_DIR, "gse87571_cells_houseman_cp.csv"))
cells87_rpc.to_csv(os.path.join(PROC_DIR, "gse87571_cells_epidish_rpc.csv"))

print("\n=== GSE87571 DECONVOLUTION (CP vs RPC) & CORR WITH AGE ===", flush=True)
deconv_rows = []
for ct in cell_types:
    r_cr = float(pearsonr(cells87_cp[ct], cells87_rpc[ct])[0])
    r_a40 = float(pearsonr(cells40_cp[ct], age40)[0])
    r_a87 = float(pearsonr(cells87_cp[ct], age87)[0])
    deconv_rows.append({
        "cell_type": ct,
        "gse40279_mean_CP": float(cells40_cp[ct].mean()),
        "gse40279_r_age": r_a40,
        "gse87571_mean_CP": float(cells87_cp[ct].mean()),
        "gse87571_mean_RPC": float(cells87_rpc[ct].mean()),
        "gse87571_r_CP_RPC": r_cr,
        "gse87571_r_age": r_a87,
    })
    print(f"  {ct:7s}: mean_CP={cells87_cp[ct].mean():.3f}, mean_RPC={cells87_rpc[ct].mean():.3f}, r(CP,RPC)={r_cr:.4f}, r(age)={r_a87:+.3f}")
pd.DataFrame(deconv_rows).to_csv(os.path.join(RES_DIR, "cell_deconvolution_summary.csv"), index=False)

C40 = cells40_cp[["B", "NK", "CD4T", "CD8T", "Mono", "Neutro"]].to_numpy(dtype=np.float64)
C87 = cells87_cp[["B", "NK", "CD4T", "CD8T", "Mono", "Neutro"]].to_numpy(dtype=np.float64)

# ------------------------------------------------------------------
# 3. Published Baseline Clocks (Horvath 2013 & Hannum 2013)
# ------------------------------------------------------------------
horvath = pd.read_csv(os.path.join(REF_DIR, "Horvath1.csv")).set_index("CpGmarker")["CoefficientTraining"]
hannum  = pd.read_csv(os.path.join(REF_DIR, "Hannum.csv")).set_index("CpGmarker")["CoefficientTraining"]
hv_c = [p for p in horvath.index if p in sp40.index]
hn_c = [p for p in hannum.index if p in sp40.index]

def predict_horvath(sp_df):
    lin = 0.695507258 + sp_df.loc[hv_c].T.to_numpy() @ horvath.loc[hv_c].to_numpy()
    return np.where(lin <= 0, 21.0 * np.exp(lin) - 1.0, 21.0 * lin + 20.0)

def predict_hannum(sp_df):
    return sp_df.loc[hn_c].T.to_numpy() @ hannum.loc[hn_c].to_numpy()

hv40, hv87 = predict_horvath(sp40), predict_horvath(sp87)
hn40, hn87 = predict_hannum(sp40), predict_hannum(sp87)

# ------------------------------------------------------------------
# 4. Exact Klemera-Doubal (2006) Model + Helpers
# ------------------------------------------------------------------
class KlemeraDoubalModel:
    def __init__(self, min_abs_r=0.10, top_k=None):
        self.min_abs_r = min_abs_r
        self.top_k = top_k

    def fit(self, X, ca):
        n, p = X.shape
        ca = np.asarray(ca, dtype=np.float64)
        ca_mean = ca.mean()
        ca_c = ca - ca_mean
        ca_var = np.sum(ca_c ** 2)

        ks = np.zeros(p); qs = np.zeros(p); s2s = np.zeros(p); rs = np.zeros(p)
        for j in range(p):
            xj = X[:, j]
            xj_mean = xj.mean()
            xj_c = xj - xj_mean
            k = np.dot(xj_c, ca_c) / ca_var
            q = xj_mean - k * ca_mean
            resid = xj - (q + k * ca)
            s2 = np.sum(resid ** 2) / (n - 2)
            denom = np.sqrt(np.dot(xj_c, xj_c) * ca_var)
            r = np.dot(xj_c, ca_c) / denom if denom > 0 else 0.0
            ks[j], qs[j], s2s[j], rs[j] = k, q, max(s2, 1e-12), r

        if self.top_k is not None:
            sel = np.argsort(np.abs(rs))[::-1][:self.top_k]
            sel = sel[np.abs(rs[sel]) > 1e-6]
        else:
            sel = np.where(np.abs(rs) >= self.min_abs_r)[0]
            if len(sel) == 0:
                sel = np.argsort(np.abs(rs))[::-1][:5]

        self.sel_ = sel
        self.k_ = ks[sel]; self.q_ = qs[sel]; self.s2_ = s2s[sel]; self.r_ = rs[sel]
        self.m_ = len(sel)

        abs_r = np.clip(np.abs(self.r_), 0.0, 0.999999)
        denom_r = np.sqrt(1.0 - abs_r ** 2)
        self.r_char_ = float(np.sum((abs_r ** 2) / denom_r) / np.sum(abs_r / denom_r))
        self.sum_r2_ = float(np.sum(self.r_ ** 2))
        self.sum_r2_over_1mr2_ = float(np.sum((abs_r ** 2) / (1.0 - abs_r ** 2)))

        ba_e_tr = self.predict_ba_e(X)
        diff = ba_e_tr - ca
        var_diff = float(np.mean((diff - diff.mean()) ** 2))
        ca_range = float(ca.max() - ca.min())
        noise_term = ((1.0 - self.r_char_ ** 2) / (self.r_char_ ** 2)) * ((ca_range ** 2) / (12.0 * self.m_))
        self.s_ba2_raw_ = var_diff - noise_term
        self.s_ba2_ = max(self.s_ba2_raw_, 1e-4)
        return self

    def predict_ba_e(self, X):
        Xs = X[:, self.sel_]
        num = np.sum((Xs - self.q_[None, :]) * (self.k_ / self.s2_)[None, :], axis=1)
        den = np.sum((self.k_ ** 2) / self.s2_)
        return num / den

    def predict_ba_ec(self, X, ca):
        Xs = X[:, self.sel_]
        ca = np.asarray(ca, dtype=np.float64)
        num = np.sum((Xs - self.q_[None, :]) * (self.k_ / self.s2_)[None, :], axis=1) + ca / self.s_ba2_
        den = np.sum((self.k_ ** 2) / self.s2_) + 1.0 / self.s_ba2_
        return num / den

def cell_adjust(X_tr, C_tr, X_te, C_te):
    c_mean = C_tr.mean(axis=0, keepdims=True)
    Cc_tr = C_tr - c_mean
    Cc_te = C_te - c_mean
    x_mean = X_tr.mean(axis=0, keepdims=True)
    B = np.linalg.solve(Cc_tr.T @ Cc_tr + 1e-8 * np.eye(Cc_tr.shape[1]), Cc_tr.T @ (X_tr - x_mean))
    return X_tr - Cc_tr @ B, X_te - Cc_te @ B, B, c_mean

def eval_metrics(y_true, y_pred):
    r = float(pearsonr(y_true, y_pred)[0])
    rho = float(spearmanr(y_true, y_pred)[0])
    mae = float(np.mean(np.abs(y_true - y_pred)))
    medae = float(np.median(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    r2 = float(1.0 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - y_true.mean()) ** 2))
    slope, intercept = np.polyfit(y_true, y_pred, 1)
    bias = float(np.mean(y_pred - y_true))
    return {"r": r, "rho": rho, "MAE": mae, "MedAE": medae, "RMSE": rmse, "R2": r2, "slope": float(slope), "intercept": float(intercept), "bias": bias}

# ------------------------------------------------------------------
# 5. Internal 5-Fold CV on GSE40279 (Zero Leakage)
# ------------------------------------------------------------------
kf = KFold(n_splits=5, shuffle=True, random_state=42)
cv_rows = []

for mode in ["unadjusted", "cell_adjusted"]:
    preds = {m: np.zeros(n40) for m in [
        "CpG_ElasticNet", "PC_OLS_top30", "PC_Ridge", "PC_ElasticNet",
        "PC_KDM_BAE_top10", "PC_KDM_BAE_top20", "PC_KDM_BAE_top30", "PC_KDM_BAE_top50",
        "PC_KDM_BAE_r015", "PC_KDM_BAE_r010", "PC_KDM_BAEC_top30", "PC_KDM_BAEC_r015"
    ]}
    for fold, (tr, te) in enumerate(kf.split(X40_raw)):
        X_tr, X_te = X40_raw[tr], X40_raw[te]
        y_tr, y_te = age40[tr], age40[te]
        if mode == "cell_adjusted":
            X_tr, X_te, _, _ = cell_adjust(X_tr, C40[tr], X_te, C40[te])
        mu = X_tr.mean(axis=0, keepdims=True)
        X_tr_c, X_te_c = X_tr - mu, X_te - mu

        # Fast CpG ElasticNet (top 1000 age-correlated CpGs inside train fold)
        yc = y_tr - y_tr.mean()
        r_cpg = np.abs((X_tr_c.T @ yc) / ((np.sqrt(np.sum(X_tr_c**2, axis=0)) + 1e-12) * np.sqrt(np.sum(yc**2))))
        top_cpg = np.argsort(r_cpg)[::-1][:1000]
        enet_cpg = ElasticNetCV(l1_ratio=0.5, alphas=np.logspace(-3, 0, 12), cv=3, max_iter=1500, n_jobs=-1, random_state=42)
        enet_cpg.fit(X_tr_c[:, top_cpg], y_tr)
        preds["CpG_ElasticNet"][te] = enet_cpg.predict(X_te_c[:, top_cpg])

        # PCA strictly on train fold
        pca = PCA(n_components=250, svd_solver="randomized", random_state=42)
        Z_tr = pca.fit_transform(X_tr_c)
        Z_te = pca.transform(X_te_c)

        preds["PC_Ridge"][te] = RidgeCV(alphas=np.logspace(-1, 5, 25)).fit(Z_tr, y_tr).predict(Z_te)
        preds["PC_ElasticNet"][te] = ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9], alphas=np.logspace(-2, 2, 15), cv=3, max_iter=2000, n_jobs=-1, random_state=42).fit(Z_tr, y_tr).predict(Z_te)

        r_pc = np.array([abs(pearsonr(Z_tr[:, j], y_tr)[0]) for j in range(Z_tr.shape[1])])
        top30 = np.argsort(r_pc)[::-1][:30]
        preds["PC_OLS_top30"][te] = LinearRegression().fit(Z_tr[:, top30], y_tr).predict(Z_te[:, top30])

        for name, kw in [
            ("PC_KDM_BAE_top10", {"top_k": 10}),
            ("PC_KDM_BAE_top20", {"top_k": 20}),
            ("PC_KDM_BAE_top30", {"top_k": 30}),
            ("PC_KDM_BAE_top50", {"top_k": 50}),
            ("PC_KDM_BAE_r015", {"min_abs_r": 0.15}),
            ("PC_KDM_BAE_r010", {"min_abs_r": 0.10}),
        ]:
            kdm = KlemeraDoubalModel(**kw).fit(Z_tr, y_tr)
            preds[name][te] = kdm.predict_ba_e(Z_te)
            if name == "PC_KDM_BAE_top30":
                preds["PC_KDM_BAEC_top30"][te] = kdm.predict_ba_ec(Z_te, y_te)
            if name == "PC_KDM_BAE_r015":
                preds["PC_KDM_BAEC_r015"][te] = kdm.predict_ba_ec(Z_te, y_te)

    print(f"\n=== INTERNAL 5-FOLD CV ON GSE40279 ({mode.upper()}) ===", flush=True)
    if mode == "unadjusted":
        for bn, bp in [("Horvath_2013", hv40), ("Hannum_2013_insample", hn40)]:
            m = eval_metrics(age40, bp)
            cv_rows.append({"dataset": "GSE40279_5foldCV", "mode": "published", "model": bn, **m})
            print(f"  {bn:22s}: r={m['r']:.4f}, MAE={m['MAE']:5.2f}y, RMSE={m['RMSE']:5.2f}y, R2={m['R2']:+.4f}, slope={m['slope']:.3f}")
    for mname, y_hat in preds.items():
        m = eval_metrics(age40, y_hat)
        cv_rows.append({"dataset": "GSE40279_5foldCV", "mode": mode, "model": mname, **m})
        print(f"  {mname:22s}: r={m['r']:.4f}, MAE={m['MAE']:5.2f}y, RMSE={m['RMSE']:5.2f}y, R2={m['R2']:+.4f}, slope={m['slope']:.3f}")

pd.DataFrame(cv_rows).to_csv(os.path.join(RES_DIR, "gse40279_5fold_cv_summary.csv"), index=False)

# ------------------------------------------------------------------
# 6. Independent External Validation on GSE87571 (n=729, 14-94y)
#    + Full K-Sweep of PCA+KDM + Technical Noise Robustness + AgeAccel Validity
# ------------------------------------------------------------------
ext_rows = []
sweep_rows = []
noise_rows = []
ageaccel_rows = []
ext_preds_store = {"sample_id": meta87["sample_id"].tolist(), "age": age87.tolist(), "gender": meta87["gender"].tolist()}

# Published baselines on GSE87571
for bn, bp in [("Horvath_2013", hv87), ("Hannum_2013", hn87)]:
    m = eval_metrics(age87, bp)
    ext_rows.append({"dataset": "GSE87571_external", "mode": "published", "model": bn, **m})
    ext_preds_store[bn] = bp.tolist()

# Noise test helper for published clocks
rng = np.random.default_rng(42)
sigmas = [0.01, 0.02, 0.03, 0.05]
n_rep = 15
hv_mat_base = sp87.loc[hv_c].T.to_numpy()
hn_mat_base = sp87.loc[hn_c].T.to_numpy()
hv_w = horvath.loc[hv_c].to_numpy()
hn_w = hannum.loc[hn_c].to_numpy()

for sig in sigmas:
    rep_hv = np.zeros((n_rep, n87))
    rep_hn = np.zeros((n_rep, n87))
    for r_i in range(n_rep):
        nhv = np.clip(hv_mat_base + rng.normal(0, sig, hv_mat_base.shape), 0.0, 1.0)
        lin = 0.695507258 + nhv @ hv_w
        rep_hv[r_i] = np.where(lin <= 0, 21.0 * np.exp(lin) - 1.0, 21.0 * lin + 20.0)
        nhn = np.clip(hn_mat_base + rng.normal(0, sig, hn_mat_base.shape), 0.0, 1.0)
        rep_hn[r_i] = nhn @ hn_w
    for bn, rmat in [("Horvath_2013", rep_hv), ("Hannum_2013", rep_hn)]:
        sd_within = float(np.mean(np.std(rmat, axis=0, ddof=1)))
        var_between = float(np.var(np.mean(rmat, axis=0), ddof=1))
        var_within = float(np.mean(np.var(rmat, axis=0, ddof=1)))
        icc = var_between / (var_between + var_within)
        noise_rows.append({"mode": "published", "model": bn, "noise_sd": sig, "replicate_SD_years": sd_within, "ICC": icc})

for mode in ["unadjusted", "cell_adjusted"]:
    X_tr, X_te = X40_raw.copy(), X87_raw.copy()
    B_cell = None; c_mean = None
    if mode == "cell_adjusted":
        X_tr, X_te, B_cell, c_mean = cell_adjust(X_tr, C40, X_te, C87)
    mu = X_tr.mean(axis=0, keepdims=True)
    X_tr_c, X_te_c = X_tr - mu, X_te - mu

    # 1. CpG ElasticNet
    yc = age40 - age40.mean()
    r_cpg = np.abs((X_tr_c.T @ yc) / ((np.sqrt(np.sum(X_tr_c**2, axis=0)) + 1e-12) * np.sqrt(np.sum(yc**2))))
    top_cpg = np.argsort(r_cpg)[::-1][:1000]
    enet_cpg = ElasticNetCV(l1_ratio=0.5, alphas=np.logspace(-3, 0, 12), cv=5, max_iter=2000, n_jobs=-1, random_state=42)
    enet_cpg.fit(X_tr_c[:, top_cpg], age40)
    pred_cpg_enet = enet_cpg.predict(X_te_c[:, top_cpg])

    # 2. Full PCA on GSE40279 (300 components)
    pca = PCA(n_components=300, svd_solver="randomized", random_state=42)
    Z_tr = pca.fit_transform(X_tr_c)
    Z_te = pca.transform(X_te_c)
    if mode == "cell_adjusted":
        np.save(os.path.join(RES_DIR, "pca_explained_variance_ratio_celladj.npy"), pca.explained_variance_ratio_)
    else:
        np.save(os.path.join(RES_DIR, "pca_explained_variance_ratio_unadj.npy"), pca.explained_variance_ratio_)

    # 3. PC-Ridge & PC-ElasticNet (Higgins-Chen 2022 paradigm)
    ridge_pc = RidgeCV(alphas=np.logspace(-1, 5, 25)).fit(Z_tr[:, :250], age40)
    pred_pc_ridge = ridge_pc.predict(Z_te[:, :250])

    enet_pc = ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9], alphas=np.logspace(-2, 2, 15), cv=5, max_iter=3000, n_jobs=-1, random_state=42).fit(Z_tr[:, :250], age40)
    pred_pc_enet = enet_pc.predict(Z_te[:, :250])

    # 4. PC-OLS top30
    r_pc = np.array([abs(pearsonr(Z_tr[:, j], age40)[0]) for j in range(250)])
    top30 = np.argsort(r_pc)[::-1][:30]
    ols30 = LinearRegression().fit(Z_tr[:, top30], age40)
    pred_pc_ols30 = ols30.predict(Z_te[:, top30])

    # 5. Full K-sweep of PCA+KDM (K = 5..250) + correlation thresholds!
    kdm_models = {}
    for K in [5, 10, 15, 20, 30, 50, 75, 100, 150, 200, 250]:
        kdm = KlemeraDoubalModel(top_k=K).fit(Z_tr[:, :250], age40)
        p_bae = kdm.predict_ba_e(Z_te[:, :250])
        p_baec = kdm.predict_ba_ec(Z_te[:, :250], age87)
        m_bae = eval_metrics(age87, p_bae)
        m_baec = eval_metrics(age87, p_baec)
        # Also compare exact PC-OLS on the SAME K PCs!
        ols_k = LinearRegression().fit(Z_tr[:, kdm.sel_], age40)
        m_olsk = eval_metrics(age87, ols_k.predict(Z_te[:, kdm.sel_]))
        sweep_rows.append({
            "mode": mode, "K": K, "r_char": kdm.r_char_, "sum_r2": kdm.sum_r2_,
            "sum_r2_over_1mr2": kdm.sum_r2_over_1mr2_, "s_ba2_raw": kdm.s_ba2_raw_,
            "KDM_BAE_r": m_bae["r"], "KDM_BAE_MAE": m_bae["MAE"], "KDM_BAE_RMSE": m_bae["RMSE"], "KDM_BAE_R2": m_bae["R2"], "KDM_BAE_slope": m_bae["slope"],
            "KDM_BAEC_r": m_baec["r"], "KDM_BAEC_MAE": m_baec["MAE"], "KDM_BAEC_slope": m_baec["slope"],
            "OLS_K_r": m_olsk["r"], "OLS_K_MAE": m_olsk["MAE"], "OLS_K_RMSE": m_olsk["RMSE"], "OLS_K_R2": m_olsk["R2"], "OLS_K_slope": m_olsk["slope"],
        })
        if K in [10, 20, 30, 50]:
            kdm_models[f"PC_KDM_BAE_top{K}"] = (kdm, p_bae)
            if K == 30:
                kdm_models["PC_KDM_BAEC_top30"] = (kdm, p_baec)

    for thr, tag in [(0.20, "r020"), (0.15, "r015"), (0.10, "r010")]:
        kdm = KlemeraDoubalModel(min_abs_r=thr).fit(Z_tr[:, :250], age40)
        p_bae = kdm.predict_ba_e(Z_te[:, :250])
        kdm_models[f"PC_KDM_BAE_{tag}"] = (kdm, p_bae)
        if tag == "r015":
            kdm_models["PC_KDM_BAEC_r015"] = (kdm, kdm.predict_ba_ec(Z_te[:, :250], age87))

    mode_preds = {
        "CpG_ElasticNet": pred_cpg_enet,
        "PC_OLS_top30": pred_pc_ols30,
        "PC_Ridge": pred_pc_ridge,
        "PC_ElasticNet": pred_pc_enet,
    }
    for kn, (_, kp) in kdm_models.items():
        mode_preds[kn] = kp

    print(f"\n=== EXTERNAL VALIDATION ON GSE87571 (n={n87}, {mode.upper()}) ===", flush=True)
    if mode == "unadjusted":
        for bn, bp in [("Horvath_2013", hv87), ("Hannum_2013", hn87)]:
            m = eval_metrics(age87, bp)
            print(f"  {bn:22s}: r={m['r']:.4f}, MAE={m['MAE']:5.2f}y, RMSE={m['RMSE']:5.2f}y, R2={m['R2']:+.4f}, slope={m['slope']:.3f}")
    for mname, y_hat in mode_preds.items():
        m = eval_metrics(age87, y_hat)
        ext_rows.append({"dataset": "GSE87571_external", "mode": mode, "model": mname, **m})
        ext_preds_store[f"{mode}_{mname}"] = y_hat.tolist()
        print(f"  {mname:22s}: r={m['r']:.4f}, MAE={m['MAE']:5.2f}y, RMSE={m['RMSE']:5.2f}y, R2={m['R2']:+.4f}, slope={m['slope']:.3f}")

        # AgeAccel biological validity (residual of y_hat ~ age87)
        sl, ic = np.polyfit(age87, y_hat, 1)
        aa = y_hat - (sl * age87 + ic)
        r_neutro = float(pearsonr(aa, cells87_cp["Neutro"])[0])
        r_cd4 = float(pearsonr(aa, cells87_cp["CD4T"])[0])
        r_cd8 = float(pearsonr(aa, cells87_cp["CD8T"])[0])
        r_mono = float(pearsonr(aa, cells87_cp["Mono"])[0])
        male_mask = meta87["gender"].str.lower().str.contains("male") & ~meta87["gender"].str.lower().str.contains("female")
        fem_mask  = meta87["gender"].str.lower().str.contains("female")
        diff_sex = float(aa[male_mask].mean() - aa[fem_mask].mean())
        p_sex = float(ttest_ind(aa[male_mask], aa[fem_mask], equal_var=False).pvalue)
        ageaccel_rows.append({
            "mode": mode, "model": mname,
            "r_Neutro": r_neutro, "r_CD4T": r_cd4, "r_CD8T": r_cd8, "r_Mono": r_mono,
            "mean_abs_r_cells": float(np.mean(np.abs([r_neutro, r_cd4, r_cd8, r_mono]))),
            "male_minus_female_yr": diff_sex, "sex_p": p_sex,
        })

    # 6. Technical Noise Robustness on GSE87571 (exact linear propagation -> ultra-fast + Monte Carlo verification!)
    # Add Gaussian noise directly to raw X87_raw (clipped to [0,1]), project through cell_adj + PCA + models!
    V250 = pca.components_[:250].T  # (50000, 250)
    sub_idx = np.arange(0, n87, 3)  # 243 representative samples across full 14-94 age range (exact & fast)
    X87_sub = X87_raw[sub_idx]
    C87_sub = C87[sub_idx]
    cell_shift = (C87_sub - c_mean) @ B_cell if mode == "cell_adjusted" else 0.0

    for sig in sigmas:
        reps = {k: np.zeros((n_rep, len(sub_idx))) for k in [
            "CpG_ElasticNet", "PC_Ridge", "PC_ElasticNet", "PC_OLS_top30",
            "PC_KDM_BAE_top10", "PC_KDM_BAE_top20", "PC_KDM_BAE_top30", "PC_KDM_BAE_top50", "PC_KDM_BAE_r015"
        ]}
        for r_i in range(n_rep):
            Xn = np.clip(X87_sub + rng.normal(0, sig, X87_sub.shape), 0.0, 1.0)
            if mode == "cell_adjusted":
                Xn = Xn - cell_shift
            Xn_c = Xn - mu
            reps["CpG_ElasticNet"][r_i] = enet_cpg.predict(Xn_c[:, top_cpg])
            Zn = Xn_c @ V250
            reps["PC_Ridge"][r_i] = ridge_pc.predict(Zn)
            reps["PC_ElasticNet"][r_i] = enet_pc.predict(Zn)
            reps["PC_OLS_top30"][r_i] = ols30.predict(Zn[:, top30])
            for kn in ["PC_KDM_BAE_top10", "PC_KDM_BAE_top20", "PC_KDM_BAE_top30", "PC_KDM_BAE_top50", "PC_KDM_BAE_r015"]:
                reps[kn][r_i] = kdm_models[kn][0].predict_ba_e(Zn)
        for kn, rmat in reps.items():
            sd_within = float(np.mean(np.std(rmat, axis=0, ddof=1)))
            var_between = float(np.var(np.mean(rmat, axis=0), ddof=1))
            var_within = float(np.mean(np.var(rmat, axis=0, ddof=1)))
            icc = var_between / (var_between + var_within)
            noise_rows.append({"mode": mode, "model": kn, "noise_sd": sig, "replicate_SD_years": sd_within, "ICC": icc})

pd.DataFrame(ext_rows).to_csv(os.path.join(RES_DIR, "gse87571_external_summary.csv"), index=False)
pd.DataFrame(sweep_rows).to_csv(os.path.join(RES_DIR, "kdm_pca_k_sweep.csv"), index=False)
pd.DataFrame(noise_rows).to_csv(os.path.join(RES_DIR, "noise_robustness_summary.csv"), index=False)
pd.DataFrame(ageaccel_rows).to_csv(os.path.join(RES_DIR, "ageaccel_validity_summary.csv"), index=False)
pd.DataFrame(ext_preds_store).to_csv(os.path.join(RES_DIR, "gse87571_predictions.csv"), index=False)

print(f"\nALL EXPERIMENTS COMPLETE in {time.time()-t0:.1f}s!", flush=True)

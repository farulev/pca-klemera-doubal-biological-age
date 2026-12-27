
import os, time, json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import KFold
from sklearn.linear_model import RidgeCV, ElasticNetCV, LinearRegression
from sklearn.decomposition import PCA

t0 = time.time()
PROC_DIR = r"F:\HUMAN LONGEVITY COMPLETED\data\processed"
RES_DIR = r"F:\HUMAN LONGEVITY COMPLETED\results"
os.makedirs(RES_DIR, exist_ok=True)

meta = pd.read_csv(os.path.join(PROC_DIR, "gse40279_meta_aligned.csv"))
ages = meta["age"].to_numpy(dtype=np.float64)
n_samples = len(ages)

# Load cell fractions (both Houseman CP and EpiDISH RPC; use Houseman CP as primary + verify RPC)
cells_cp = pd.read_csv(os.path.join(PROC_DIR, "gse40279_cells_houseman_cp.csv"), index_col=0).loc[meta["sample_id"]]
# Use 6 independent cell types (drop Eosino which is ~0.001 and avoids sum-to-1 collinearity)
C_mat = cells_cp[["B", "NK", "CD4T", "CD8T", "Mono", "Neutro"]].to_numpy(dtype=np.float64)

# Load probe stats and select top 50,000 most variable clean CpGs (std > 0.01, na_count == 0)
# Note: in strict CV, even probe variance selection should be inside each fold OR we use all clean probes with std > 0.02?
# Even better: 473,034 probes -> select top 50,000 by training-fold variance INSIDE each fold?
# Wait: reading 473,034 rows from memmap takes ~1s, and selecting top 50k per fold takes ~1s! Let's check how many probes have std > 0.02.
stats = pd.read_csv(os.path.join(PROC_DIR, "gse40279_probe_stats.csv"))
clean_idx = np.where((stats["na_count"] == 0) & (stats["std"] > 0.02))[0]
print(f"Clean probes with na==0 & std>0.02: {len(clean_idx)} / {len(stats)}")

# Load clean probes into float32 RAM (say top 80,000 by std? Let's check len(clean_idx) first, cap at 50,000 by global unsupervised variance if > 50k,
# or even better: unsupervised variance filter has ZERO label leakage, and we compute PCA strictly on train fold!)
# Let's take top 50,000 most variable clean CpGs (unsupervised, standard Higgins-Chen 2022 practice).
order_std = np.argsort(stats["std"].to_numpy())[::-1]
valid_mask = (stats["na_count"].to_numpy() == 0) & (stats["std"].to_numpy() > 1e-4)
top50k_idx = np.array([i for i in order_std if valid_mask[i]][:50000], dtype=np.int64)
top50k_idx.sort()
np.save(os.path.join(PROC_DIR, "top50k_probe_idx.npy"), top50k_idx)

mm = np.memmap(os.path.join(PROC_DIR, "gse40279_all_beta.dat"), dtype=np.float32, mode="r", shape=(len(stats), n_samples))
# Transpose to (n_samples, 50000) float64 for clean linear algebra (~260 MB)
X_raw = np.array(mm[top50k_idx, :].T, dtype=np.float64)
del mm
print(f"Loaded X_raw shape={X_raw.shape} in {time.time()-t0:.1f}s")

# Exact Klemera & Doubal (2006) implementation (matching BioAge R package by Kwon & Belsky 2021)
class KlemeraDoubalModel:
    def __init__(self, min_abs_r=0.10, top_k=None):
        self.min_abs_r = min_abs_r
        self.top_k = top_k

    def fit(self, X, ca):
        # X: (n, p) biomarkers (here PCA components), ca: (n,) chronological age
        n, p = X.shape
        ca = np.asarray(ca, dtype=np.float64)
        ca_mean = ca.mean()
        ca_c = ca - ca_mean
        ca_var = np.sum(ca_c ** 2)

        ks = np.zeros(p)
        qs = np.zeros(p)
        s2s = np.zeros(p)
        rs = np.zeros(p)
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

        # Select biomarkers
        if self.top_k is not None:
            sel = np.argsort(np.abs(rs))[::-1][:self.top_k]
            sel = sel[np.abs(rs[sel]) > 1e-6]
        else:
            sel = np.where(np.abs(rs) >= self.min_abs_r)[0]
            if len(sel) == 0:
                sel = np.argsort(np.abs(rs))[::-1][:5]

        self.sel_ = sel
        self.k_ = ks[sel]
        self.q_ = qs[sel]
        self.s2_ = s2s[sel]
        self.r_ = rs[sel]
        self.m_ = len(sel)

        # Characteristic correlation r_char (Klemera & Doubal 2006 eq. 30)
        abs_r = np.clip(np.abs(self.r_), 0.0, 0.999999)
        denom_r = np.sqrt(1.0 - abs_r ** 2)
        self.r_char_ = np.sum((abs_r ** 2) / denom_r) / np.sum(abs_r / denom_r)

        # Compute BA_E on training set to estimate s_BA^2 (Klemera & Doubal 2006 eq. 26)
        ba_e_tr = self.predict_ba_e(X)
        diff = ba_e_tr - ca
        var_diff = np.mean((diff - diff.mean()) ** 2)
        ca_range = ca.max() - ca.min()
        noise_term = ((1.0 - self.r_char_ ** 2) / (self.r_char_ ** 2)) * ((ca_range ** 2) / (12.0 * self.m_))
        self.s_ba2_raw_ = var_diff - noise_term
        self.s_ba2_ = max(self.s_ba2_raw_, 1e-4)  # floor if negative
        self.sum_k2_s2_ = float(np.sum((self.k_ ** 2) / self.s2_))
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

def cell_adjust_fit_transform(X_tr, C_tr, X_te, C_te):
    # Fit OLS X_tr ~ [1, C_tr_centered] on training set only, subtract C effect
    c_mean = C_tr.mean(axis=0, keepdims=True)
    Cc_tr = C_tr - c_mean
    Cc_te = C_te - c_mean
    # Solve (Cc_tr^T Cc_tr + 1e-8 I) B = Cc_tr^T (X_tr - X_tr.mean)
    x_mean = X_tr.mean(axis=0, keepdims=True)
    B = np.linalg.solve(Cc_tr.T @ Cc_tr + 1e-8 * np.eye(Cc_tr.shape[1]), Cc_tr.T @ (X_tr - x_mean))
    return X_tr - Cc_tr @ B, X_te - Cc_te @ B

def eval_metrics(y_true, y_pred):
    r = float(pearsonr(y_true, y_pred)[0])
    rho = float(spearmanr(y_true, y_pred)[0])
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    r2 = float(1.0 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - y_true.mean()) ** 2))
    slope, intercept = np.polyfit(y_true, y_pred, 1)
    return {"r": r, "rho": rho, "MAE": mae, "RMSE": rmse, "R2": r2, "slope": float(slope), "intercept": float(intercept)}

# Run strict 5-fold CV on GSE40279 (both Unadjusted and Cell-Adjusted!)
kf = KFold(n_splits=5, shuffle=True, random_state=42)

summary = []
for mode in ["unadjusted", "cell_adjusted"]:
    preds = {
        "CpG_ElasticNet": np.zeros(n_samples),
        "PC_OLS_top30": np.zeros(n_samples),
        "PC_Ridge": np.zeros(n_samples),
        "PC_ElasticNet": np.zeros(n_samples),
        "PC_KDM_BAE_top10": np.zeros(n_samples),
        "PC_KDM_BAE_top20": np.zeros(n_samples),
        "PC_KDM_BAE_top30": np.zeros(n_samples),
        "PC_KDM_BAE_top50": np.zeros(n_samples),
        "PC_KDM_BAE_r015": np.zeros(n_samples),
        "PC_KDM_BAE_r010": np.zeros(n_samples),
        "PC_KDM_BAEC_top30": np.zeros(n_samples),
        "PC_KDM_BAEC_r015": np.zeros(n_samples),
    }
    kdm_diag = []

    for fold, (tr, te) in enumerate(kf.split(X_raw)):
        X_tr, X_te = X_raw[tr], X_raw[te]
        y_tr, y_te = ages[tr], ages[te]

        if mode == "cell_adjusted":
            X_tr, X_te = cell_adjust_fit_transform(X_tr, C_mat[tr], X_te, C_mat[te])

        # Center by training mean (Higgins-Chen 2022 PC-clock uses centered beta matrix for SVD/PCA)
        mu = X_tr.mean(axis=0, keepdims=True)
        X_tr_c = X_tr - mu
        X_te_c = X_te - mu

        # 1. CpG ElasticNet (top 5,000 age-correlated CpGs inside train fold for speed + standard screening)
        yc = y_tr - y_tr.mean()
        cov = X_tr_c.T @ yc
        sdx = np.sqrt(np.sum(X_tr_c ** 2, axis=0)) + 1e-12
        r_cpg = np.abs(cov / (sdx * np.sqrt(np.sum(yc ** 2))))
        top_cpg = np.argsort(r_cpg)[::-1][:2000]
        enet_cpg = ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9], alphas=np.logspace(-3, 0, 15), cv=3, max_iter=3000, random_state=42)
        enet_cpg.fit(X_tr_c[:, top_cpg], y_tr)
        preds["CpG_ElasticNet"][te] = enet_cpg.predict(X_te_c[:, top_cpg])

        # 2. Full SVD PCA on training fold (max rank = len(tr)-1 = 524, fast via Gram matrix or sklearn PCA!)
        pca = PCA(n_components=min(250, len(tr) - 1), svd_solver="randomized", random_state=42)
        Z_tr = pca.fit_transform(X_tr_c)
        Z_te = pca.transform(X_te_c)

        # Standardize PCs? Check: KDM is scale-invariant (k_j / s_j^2 * (x_j - q_j) cancels scale of x_j!),
        # while Ridge/ElasticNet benefit from standardized or raw PCs (Higgins-Chen uses raw PCs with ElasticNet).
        # Let's use raw PCs for PC_Ridge/PC_ElasticNet (standard Higgins-Chen 2022) and verify KDM scale invariance.
        ridge_pc = RidgeCV(alphas=np.logspace(-1, 5, 25))
        ridge_pc.fit(Z_tr, y_tr)
        preds["PC_Ridge"][te] = ridge_pc.predict(Z_te)

        enet_pc = ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9], alphas=np.logspace(-2, 2, 20), cv=3, max_iter=5000, random_state=42)
        enet_pc.fit(Z_tr, y_tr)
        preds["PC_ElasticNet"][te] = enet_pc.predict(Z_te)

        # OLS on top 30 age-correlated PCs (direct apples-to-apples comparison with KDM top30!)
        r_pc = np.array([abs(pearsonr(Z_tr[:, j], y_tr)[0]) for j in range(Z_tr.shape[1])])
        top30 = np.argsort(r_pc)[::-1][:30]
        ols30 = LinearRegression().fit(Z_tr[:, top30], y_tr)
        preds["PC_OLS_top30"][te] = ols30.predict(Z_te[:, top30])

        # KDM variants on PCA components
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
                kdm_diag.append({"fold": fold, "m": kdm.m_, "r_char": round(kdm.r_char_, 4), "s_ba2_raw": round(kdm.s_ba2_raw_, 2), "sum_r2": round(float(np.sum(kdm.r_**2)), 4)})
            if name == "PC_KDM_BAE_r015":
                preds["PC_KDM_BAEC_r015"][te] = kdm.predict_ba_ec(Z_te, y_te)

    print(f"\n=== GSE40279 5-FOLD CV ({mode.upper()}) ===")
    print("KDM top30 diagnostics:", kdm_diag)
    for mname, y_hat in preds.items():
        m = eval_metrics(ages, y_hat)
        summary.append({"mode": mode, "model": mname, **m})
        print(f"  {mname:20s}: r={m['r']:.4f}, MAE={m['MAE']:5.2f}y, RMSE={m['RMSE']:5.2f}y, R2={m['R2']:+.4f}, slope={m['slope']:.3f}")

pd.DataFrame(summary).to_csv(os.path.join(RES_DIR, "gse40279_5fold_cv_summary.csv"), index=False)
print(f"\nSaved CV summary in {time.time()-t0:.1f}s")

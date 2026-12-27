
import os, gzip, time
import numpy as np
import pandas as pd

t0 = time.time()
ORIG_BETA = r"F:\HUMAN LONGEVITY ORIGGINAL\PCA & Klemera-Dubal\data\GSE40279\GSE40279_average_beta.txt.gz"
OUT_DIR = r"F:\HUMAN LONGEVITY COMPLETED\data\processed"
os.makedirs(OUT_DIR, exist_ok=True)

meta = pd.read_csv(r"F:\HUMAN LONGEVITY COMPLETED\data\GSE40279\GSE40279_metadata.csv")
meta["age"] = meta["age (y)"].astype(float)
meta_map = meta.set_index("sample_id")

# Load reference probe sets
epidish_df = pd.read_csv(r"F:\HUMAN LONGEVITY COMPLETED\data\refs\centDHSbloodDMC.csv", index_col=0)
horvath_df = pd.read_csv(r"F:\HUMAN LONGEVITY COMPLETED\data\refs\Horvath1.csv")
hannum_df = pd.read_csv(r"F:\HUMAN LONGEVITY COMPLETED\data\refs\Hannum.csv")

special_probes = set(epidish_df.index) | set(horvath_df["CpGmarker"]) | set(hannum_df["CpGmarker"])
print(f"Reference probes: EpiDISH={len(epidish_df)}, Horvath={len(horvath_df)}, Hannum={len(hannum_df)}, union={len(special_probes)}")

# Single-pass streaming over GSE40279_average_beta.txt.gz
with gzip.open(ORIG_BETA, "rt", encoding="utf-8") as f:
    header = f.readline().rstrip("\r\n").split("\t")
    sample_ids = header[1:]
    n_samples = len(sample_ids)
    # Align metadata strictly to matrix column order
    meta_aligned = meta_map.loc[sample_ids].reset_index()
    ages = meta_aligned["age"].to_numpy(dtype=np.float64)
    ages_c = ages - ages.mean()
    ages_ss = np.sqrt(np.sum(ages_c ** 2))

    meta_aligned.to_csv(os.path.join(OUT_DIR, "gse40279_meta_aligned.csv"), index=False)
    print(f"Aligned {n_samples} samples. Age mean={ages.mean():.2f}, sd={ages.std():.2f}, range=[{ages.min()}, {ages.max()}]")

    probe_names = []
    probe_means = []
    probe_stds = []
    probe_nas = []
    probe_corrs = []
    special_dict = {}

    # Also store all clean probes in a float32 array? 473034 x 656 x 4 = 1.24 GB - very safe!
    # Wait: let's store directly into a preallocated float32 memmap on disk so RAM stays < 200 MB!
    mm_path = os.path.join(OUT_DIR, "gse40279_all_beta.dat")
    mm = np.memmap(mm_path, dtype=np.float32, mode="w+", shape=(473034, n_samples))

    idx = 0
    for line in f:
        parts = line.rstrip("\r\n").split("\t")
        pid = parts[0]
        vals = np.array([float(x) if (x and x != "NA" and x != "NaN") else np.nan for x in parts[1:]], dtype=np.float32)
        na_cnt = int(np.isnan(vals).sum())
        if na_cnt > 0:
            med = float(np.nanmedian(vals)) if na_cnt < n_samples else 0.0
            vals_imp = np.where(np.isnan(vals), med, vals)
        else:
            vals_imp = vals
        mm[idx] = vals_imp
        m = float(vals_imp.mean())
        sd = float(vals_imp.std())
        if sd > 1e-8:
            vc = vals_imp.astype(np.float64) - m
            r = float(np.dot(vc, ages_c) / (np.sqrt(np.dot(vc, vc)) * ages_ss))
        else:
            r = 0.0
        probe_names.append(pid)
        probe_means.append(m)
        probe_stds.append(sd)
        probe_nas.append(na_cnt)
        probe_corrs.append(r)
        if pid in special_probes:
            special_dict[pid] = vals_imp.copy()
        idx += 1
        if idx % 100000 == 0:
            print(f"  Parsed {idx} probes in {time.time()-t0:.1f}s...", flush=True)

    mm.flush()
    del mm

stats = pd.DataFrame({
    "probe": probe_names,
    "mean": probe_means,
    "std": probe_stds,
    "na_count": probe_nas,
    "corr_age": probe_corrs,
})
stats.to_csv(os.path.join(OUT_DIR, "gse40279_probe_stats.csv"), index=False)

# Save special probes
sp_names = sorted(special_dict.keys())
sp_mat = np.vstack([special_dict[p] for p in sp_names])
np.save(os.path.join(OUT_DIR, "gse40279_special_beta.npy"), sp_mat)
pd.Series(sp_names).to_csv(os.path.join(OUT_DIR, "gse40279_special_probes.csv"), index=False, header=["probe"])

print(f"DONE GSE40279 in {time.time()-t0:.1f}s! Total probes={idx}, special found={len(sp_names)}/{len(special_probes)}")
print("Top 10 age-correlated probes in GSE40279:")
print(stats.reindex(stats["corr_age"].abs().sort_values(ascending=False).index).head(10).to_string(index=False))

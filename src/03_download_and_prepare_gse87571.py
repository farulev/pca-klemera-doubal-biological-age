
import os, gzip, time, urllib.request
import numpy as np
import pandas as pd

t0 = time.time()
RAW_DIR = r"F:\HUMAN LONGEVITY COMPLETED\data\GSE87571"
OUT_DIR = r"F:\HUMAN LONGEVITY COMPLETED\data\processed"
os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

files = [
    ("GSE87571_matrix1of2.txt.gz", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE87nnn/GSE87571/suppl/GSE87571_matrix1of2.txt.gz", 1465794128),
    ("GSE87571_matrix2of2.txt.gz", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE87nnn/GSE87571/suppl/GSE87571_matrix2of2.txt.gz", 1469849555),
]

for fn, url, expected_sz in files:
    fp = os.path.join(RAW_DIR, fn)
    if os.path.exists(fp) and os.path.getsize(fp) == expected_sz:
        print(f"Already downloaded {fn} ({expected_sz/1e6:.1f} MB)", flush=True)
        continue
    print(f"Downloading {fn} ({expected_sz/1e6:.1f} MB)...", flush=True)
    td = time.time()
    # Resume if partial
    pos = os.path.getsize(fp) if os.path.exists(fp) else 0
    headers = {"Range": f"bytes={pos}-"} if pos > 0 else {}
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as resp, open(fp, "ab" if pos > 0 else "wb") as out:
        done = pos
        last_print = done
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if done - last_print >= 250 * 1024 * 1024:
                mb_s = (done - pos) / 1e6 / max(time.time() - td, 0.1)
                print(f"  {fn}: {done/1e6:.0f}/{expected_sz/1e6:.0f} MB ({mb_s:.1f} MB/s)", flush=True)
                last_print = done
    print(f"Finished {fn} in {time.time()-td:.1f}s, size={os.path.getsize(fp)}", flush=True)

# Load GSE40279 probe index for exact alignment
p40 = pd.read_csv(os.path.join(OUT_DIR, "gse40279_probe_stats.csv"))
probe_to_idx = {p: i for i, p in enumerate(p40["probe"])}
n_probes_40 = len(p40)

# Load GSE87571 metadata, filter to valid numeric age
meta = pd.read_csv(os.path.join(RAW_DIR, "GSE87571_metadata.csv"))
meta["age_num"] = pd.to_numeric(meta["age"], errors="coerce")
meta_valid = meta.dropna(subset=["age_num"]).copy()
meta_valid["age"] = meta_valid["age_num"].astype(float)
valid_set = set(meta_valid["sample_id"])
print(f"GSE87571 valid-age samples: {len(meta_valid)}/{len(meta)}")

# Read headers of both matrices to build sample column map
sample_order = []
file_col_indices = []
for fn, _, _ in files:
    fp = os.path.join(RAW_DIR, fn)
    with gzip.open(fp, "rt", encoding="utf-8") as f:
        hdr = f.readline().rstrip("\r\n").split("\t")
    cols = []
    for ci in range(1, len(hdr)):
        cname = hdr[ci]
        # Skip .1 detection p-value columns
        if cname.endswith(".1"):
            continue
        if cname in valid_set:
            cols.append((ci, cname))
            sample_order.append(cname)
    file_col_indices.append(cols)
    print(f"  {fn}: matched {len(cols)} valid-age beta columns")

n_samp = len(sample_order)
meta_aligned = meta_valid.set_index("sample_id").loc[sample_order].reset_index()
meta_aligned.to_csv(os.path.join(OUT_DIR, "gse87571_meta_aligned.csv"), index=False)

# Preallocate float32 memmap aligned to GSE40279 probe index (filled with NaN initially)
mm_path = os.path.join(OUT_DIR, "gse87571_all_beta.dat")
mm = np.memmap(mm_path, dtype=np.float32, mode="w+", shape=(n_probes_40, n_samp))
mm[:] = np.nan

present_mask = np.zeros(n_probes_40, dtype=np.bool_)
na_counts = np.zeros(n_probes_40, dtype=np.int32)

col_offset = 0
for fi, (fn, _, _) in enumerate(files):
    fp = os.path.join(RAW_DIR, fn)
    cols = file_col_indices[fi]
    c_idxs = [c[0] for c in cols]
    n_c = len(c_idxs)
    tp = time.time()
    matched = 0
    with gzip.open(fp, "rt", encoding="utf-8") as f:
        f.readline()  # skip header
        for li, line in enumerate(f):
            parts = line.rstrip("\r\n").split("\t")
            pid = parts[0]
            pidx = probe_to_idx.get(pid)
            if pidx is None:
                continue
            vals = np.array([float(parts[ci]) if (parts[ci] and parts[ci] != "NA" and parts[ci] != "NaN") else np.nan for ci in c_idxs], dtype=np.float32)
            mm[pidx, col_offset:col_offset+n_c] = vals
            present_mask[pidx] = True
            na_counts[pidx] += int(np.isnan(vals).sum())
            matched += 1
            if (li + 1) % 150000 == 0:
                print(f"  Parsed {fn} line {li+1} (matched {matched}) in {time.time()-tp:.1f}s...", flush=True)
    col_offset += n_c
    print(f"Done parsing {fn}: matched={matched} probes in {time.time()-tp:.1f}s", flush=True)

mm.flush()
np.save(os.path.join(OUT_DIR, "gse87571_present_mask.npy"), present_mask)
np.save(os.path.join(OUT_DIR, "gse87571_na_counts.npy"), na_counts)
del mm

print(f"ALL GSE87571 DONE in {time.time()-t0:.1f}s! Common probes with GSE40279: {int(present_mask.sum())}/{n_probes_40}, samples={n_samp}")

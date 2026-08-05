import numpy as np
import pandas as pd
import os
import json

# ================================================================
# CONFIGURATION — CHANGE PER COMBINATION RUN
# ================================================================
COMBO_NAME = "combo_C"     # change to "combo_D" for the second run
# ================================================================

SMORFFI_DIR = "/media/aizen/787A62357A61F074/DBMS_proj/RFFI_Smorffi"
V_DIR       = f"/media/aizen/787A62357A61F074/smorffi_processed_{COMBO_NAME}"
OUTPUT_DIR  = f"/media/aizen/787A62357A61F074/smorffi_external_pool_{COMBO_NAME}"
os.makedirs(OUTPUT_DIR, exist_ok=True)

SAMPLES_PER_DEVICE = 300
PREAMBLE_LEN = 288

with open(os.path.join(V_DIR, "preprocessing_meta.json")) as f:
    META = json.load(f)

SHARED_TRAIN_MAX = META["shared_train_max"]
USED_FILES = set(META["selected_files"])
print(f"[{COMBO_NAME}] Shared train_max (reused, not recomputed): {SHARED_TRAIN_MAX:.6f}")
print(f"Excluding {len(USED_FILES)} files used in this combo: {sorted(USED_FILES)}")

def parse_preamble(preamble_str):
    cleaned = str(preamble_str).strip().replace('[', '').replace(']', '')
    tokens = cleaned.split()
    samples, i = [], 0
    while i < len(tokens):
        token = tokens[i]
        if not token.endswith('j'):
            if i + 1 < len(tokens) and tokens[i + 1].endswith('j'):
                try:
                    samples.append(complex(token + tokens[i + 1]))
                except ValueError:
                    pass
                i += 2
            else:
                i += 1
        else:
            try:
                samples.append(complex(token))
            except ValueError:
                pass
            i += 1
    return np.array(samples, dtype=np.complex128)

all_files = sorted([f for f in os.listdir(SMORFFI_DIR) if f.endswith('_pre.csv')])
external_files = [f for f in all_files if f not in USED_FILES]
print(f"Total files: {len(all_files)}  Used: {len(USED_FILES)}  External pool: {len(external_files)}")

all_windows, all_labels, mac_lookup = [], [], {}
for label, filename in enumerate(external_files):
    filepath = os.path.join(SMORFFI_DIR, filename)
    df = pd.read_csv(filepath, header=0, nrows=SAMPLES_PER_DEVICE + 50)
    windows, skipped = [], 0
    for idx in range(len(df)):
        if len(windows) >= SAMPLES_PER_DEVICE:
            break
        try:
            p = parse_preamble(df.iloc[idx, 2])
            if len(p) != PREAMBLE_LEN:
                skipped += 1
                continue
            windows.append(np.stack([p.real.astype(np.float32), p.imag.astype(np.float32)], axis=0))
        except Exception:
            skipped += 1
    if len(windows) < SAMPLES_PER_DEVICE:
        print(f"  WARNING device {label} ({filename}): only {len(windows)} usable, skipping")
        continue
    windows = np.stack(windows[:SAMPLES_PER_DEVICE], axis=0)
    windows = (windows / SHARED_TRAIN_MAX).astype(np.float32)
    windows = np.clip(windows, -1.0, 1.0)
    all_windows.append(windows)
    all_labels.extend([label] * SAMPLES_PER_DEVICE)
    mac_lookup[label] = filename.replace('_pre.csv', '').replace('_', ':')
    if (label + 1) % 20 == 0:
        print(f"  Processed {label+1}/{len(external_files)}...")

all_windows = np.concatenate(all_windows, axis=0)
all_labels = np.array(all_labels, dtype=np.int32)
print(f"\n[{COMBO_NAME}] Final external pool shape: {all_windows.shape}")
print(f"Unique external devices: {len(np.unique(all_labels))}")

np.save(os.path.join(OUTPUT_DIR, "external_pool_windows.npy"), all_windows)
np.save(os.path.join(OUTPUT_DIR, "external_pool_labels.npy"), all_labels)
with open(os.path.join(OUTPUT_DIR, "external_pool_macs.json"), "w") as f:
    json.dump(mac_lookup, f, indent=2)

print(f"\nSaved to {OUTPUT_DIR}. Upload alongside smorffi_processed_{COMBO_NAME}/.")

import numpy as np
import pandas as pd
import os
import json

# ================================================================
# CONFIGURATION
# ================================================================
COMBO_NAME       = "combo_F_9auth"
SELECTED_INDICES = [8, 22, 42, 58, 63, 82, 92, 97, 108, 117]   # 10 devices, 0 overlap with A-E
N_AUTH           = 9    # devices 0-8 = Auth, device 9 = Intruder
# ================================================================

SMORFFI_DIR = "/media/aizen/787A62357A61F074/DBMS_proj/RFFI_Smorffi"
OUTPUT_DIR  = f"/media/aizen/787A62357A61F074/smorffi_processed_{COMBO_NAME}"
os.makedirs(OUTPUT_DIR, exist_ok=True)

TRAIN_SIZE, TEST_SIZE, PREAMBLE_LEN = 700, 300, 288
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

AUTH_DEVICES = list(range(N_AUTH))
INTRUDER_IDX = N_AUTH
LABELS = {i: 'Auth' for i in AUTH_DEVICES}
LABELS[INTRUDER_IDX] = 'INTRUDER'

all_files = sorted([f for f in os.listdir(SMORFFI_DIR) if f.endswith('_pre.csv')])
print(f"Total device files found: {len(all_files)}")
selected_files = [all_files[i] for i in SELECTED_INDICES]

print(f"\n[{COMBO_NAME}] Selected {len(selected_files)} devices ({N_AUTH} Auth + 1 Intruder):")
for i, f in enumerate(selected_files):
    mac = f.replace('_pre.csv', '').replace('_', ':')
    print(f"  Device {i}: {mac} [{LABELS[i]}]  (file: {f}, index: {SELECTED_INDICES[i]})")

prefixes = set(f[:8] for f in selected_files)
print(f"\nPrefixes: {sorted(prefixes)}  ({'OK spans multiple' if len(prefixes)>1 else 'WARNING single prefix'})")

# Overlap check against EVERY prior combination, including the first 9-device one
PRIOR_COMBOS = {
    "combo_A": [0,20,40,60,80,110], "combo_B": [10,33,55,68,90,118],
    "combo_C": [5,45,62,85,100,115], "combo_D": [15,28,48,72,95,120],
    "combo_E": [3,18,37,52,73,77,88,103,112,122],
}
overlap_found = False
for name, idxs in PRIOR_COMBOS.items():
    overlap = set(SELECTED_INDICES) & set(idxs)
    if overlap:
        print(f"  WARNING: overlaps with {name} at {overlap}")
        overlap_found = True
if not overlap_found:
    print("  OK: zero overlap with any prior combination (A-E).\n")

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

def load_device(filepath):
    df = pd.read_csv(filepath, header=0)
    windows, skipped = [], 0
    for idx in range(len(df)):
        try:
            p = parse_preamble(df.iloc[idx, 2])
            if len(p) != PREAMBLE_LEN:
                skipped += 1
                continue
            windows.append(np.stack([p.real.astype(np.float32), p.imag.astype(np.float32)], axis=0))
        except Exception:
            skipped += 1
    if skipped:
        print(f"    Warning: skipped {skipped} records")
    else:
        print(f"    All {len(windows)} records parsed successfully")
    return np.stack(windows, axis=0)

print(f"Loading and splitting all {len(selected_files)} devices...")
raw_train, raw_test = {}, {}
for dev_label, filename in enumerate(selected_files):
    filepath = os.path.join(SMORFFI_DIR, filename)
    print(f"\nDevice {dev_label} ({filename}) [{LABELS[dev_label]}]:")
    all_windows = load_device(filepath)
    if len(all_windows) < TRAIN_SIZE + TEST_SIZE:
        raise RuntimeError(
            f"Device {dev_label}: only {len(all_windows)} usable records, need "
            f"{TRAIN_SIZE + TEST_SIZE}. Pick a different index for this slot and rerun — "
            f"do not lower TRAIN_SIZE/TEST_SIZE, that would break comparability with prior combos."
        )
    idx = np.random.permutation(len(all_windows))
    all_windows = all_windows[idx]
    raw_train[dev_label] = all_windows[:TRAIN_SIZE]
    raw_test[dev_label]  = all_windows[TRAIN_SIZE:TRAIN_SIZE+TEST_SIZE]

# Shared cohort-wide scale, fit from all N_AUTH Auth devices' TRAIN data combined
auth_train_combined = np.concatenate([raw_train[d] for d in AUTH_DEVICES], axis=0)
shared_train_max = np.abs(auth_train_combined).max()
print(f"\n[{COMBO_NAME}] SHARED cohort train_max (from {N_AUTH} Auth devices, "
      f"{auth_train_combined.shape[0]} pooled samples): {shared_train_max:.6f}")

def apply_shared_scale(windows, shared_max):
    normalized = (windows / shared_max).astype(np.float32)
    n_clipped = int(np.sum(np.abs(normalized) > 1.0))
    if n_clipped > 0:
        print(f"    Note: clipped {n_clipped} values exceeding [-1,1]")
        normalized = np.clip(normalized, -1.0, 1.0)
    return normalized

final_train, final_test = {}, {}
for d in AUTH_DEVICES:
    final_train[d] = apply_shared_scale(raw_train[d], shared_train_max)
    final_test[d]  = apply_shared_scale(raw_test[d], shared_train_max)
final_test[INTRUDER_IDX] = apply_shared_scale(raw_test[INTRUDER_IDX], shared_train_max)

print("\nVerification and save:")
for d in AUTH_DEVICES:
    assert final_train[d].shape == (TRAIN_SIZE, 2, PREAMBLE_LEN)
    assert final_test[d].shape  == (TEST_SIZE, 2, PREAMBLE_LEN)
    np.save(os.path.join(OUTPUT_DIR, f"device_{d}_train.npy"), final_train[d])
    np.save(os.path.join(OUTPUT_DIR, f"device_{d}_test.npy"), final_test[d])
np.save(os.path.join(OUTPUT_DIR, f"device_{INTRUDER_IDX}_test.npy"), final_test[INTRUDER_IDX])

meta = {
    "combo_name": COMBO_NAME,
    "n_auth": N_AUTH,
    "intruder_idx": INTRUDER_IDX,
    "shared_train_max": float(shared_train_max),
    "random_seed": RANDOM_SEED,
    "selected_indices": SELECTED_INDICES,
    "selected_files": selected_files,
    "device_macs": {i: f.replace('_pre.csv', '').replace('_', ':') for i, f in enumerate(selected_files)},
}
with open(os.path.join(OUTPUT_DIR, "preprocessing_meta.json"), "w") as f:
    json.dump(meta, f, indent=2)

print(f"\n[{COMBO_NAME}] Done. {N_AUTH} Auth devices, 1 Intruder. Output: {OUTPUT_DIR}")
print(f"Upload smorffi_processed_{COMBO_NAME}/ to Drive.")

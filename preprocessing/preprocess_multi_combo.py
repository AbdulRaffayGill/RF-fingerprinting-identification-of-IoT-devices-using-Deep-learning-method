import numpy as np
import pandas as pd
import os
import json

# ================================================================
# CONFIGURATION — CHANGE THESE TWO LINES PER COMBINATION RUN
# ================================================================
COMBO_NAME        = "combo_C"                         # change to "combo_D" for the second run
SELECTED_INDICES  = [5, 45, 62, 85, 100, 115]          # change to [15, 28, 48, 72, 95, 120] for combo_D
# ================================================================

SMORFFI_DIR = "/media/aizen/787A62357A61F074/DBMS_proj/RFFI_Smorffi"
OUTPUT_DIR  = f"/media/aizen/787A62357A61F074/smorffi_processed_{COMBO_NAME}"
os.makedirs(OUTPUT_DIR, exist_ok=True)

TRAIN_SIZE, TEST_SIZE, PREAMBLE_LEN = 700, 300, 288
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
LABELS = {0:'Auth',1:'Auth',2:'Auth',3:'Auth',4:'Auth',5:'INTRUDER'}

all_files = sorted([f for f in os.listdir(SMORFFI_DIR) if f.endswith('_pre.csv')])
print(f"Total device files found: {len(all_files)}")
selected_files = [all_files[i] for i in SELECTED_INDICES]

print(f"\n[{COMBO_NAME}] Selected 6 devices:")
for i, f in enumerate(selected_files):
    mac = f.replace('_pre.csv', '').replace('_', ':')
    print(f"  Device {i}: {mac} [{LABELS[i]}]  (file: {f}, index: {SELECTED_INDICES[i]})")

prefixes = set(f[:8] for f in selected_files)
print(f"\nPrefixes: {sorted(prefixes)}")
if len(prefixes) < 2:
    print("  WARNING: all selected devices share one MAC prefix — re-pick indices.")
else:
    print("  OK: spans multiple prefixes.")

# Sanity check: make sure this combo doesn't overlap with previously used combos
PRIOR_COMBOS = {
    "combo_A": [0, 20, 40, 60, 80, 110],
    "combo_B": [10, 33, 55, 68, 90, 118],
}
overlap_found = False
for name, idxs in PRIOR_COMBOS.items():
    overlap = set(SELECTED_INDICES) & set(idxs)
    if overlap:
        print(f"  WARNING: overlaps with {name} at indices {overlap}")
        overlap_found = True
if not overlap_found:
    print("  OK: no overlap with prior combinations (combo_A, combo_B).")
print()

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

print(f"Loading and splitting all 6 devices for {COMBO_NAME}...")
raw_train, raw_test = {}, {}
for dev_label, filename in enumerate(selected_files):
    filepath = os.path.join(SMORFFI_DIR, filename)
    print(f"\nDevice {dev_label} ({filename}):")
    all_windows = load_device(filepath)
    if len(all_windows) < TRAIN_SIZE + TEST_SIZE:
        raise RuntimeError(f"Device {dev_label}: only {len(all_windows)} records, need {TRAIN_SIZE+TEST_SIZE}")
    idx = np.random.permutation(len(all_windows))
    all_windows = all_windows[idx]
    raw_train[dev_label] = all_windows[:TRAIN_SIZE]
    raw_test[dev_label]  = all_windows[TRAIN_SIZE:TRAIN_SIZE+TEST_SIZE]

AUTH_DEVICES = [0, 1, 2, 3, 4]
auth_train_combined = np.concatenate([raw_train[d] for d in AUTH_DEVICES], axis=0)
shared_train_max = np.abs(auth_train_combined).max()
print(f"\n[{COMBO_NAME}] SHARED cohort train_max: {shared_train_max:.6f}")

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
final_test[5] = apply_shared_scale(raw_test[5], shared_train_max)

print("\nVerification and save:")
for d in AUTH_DEVICES:
    assert final_train[d].shape == (TRAIN_SIZE, 2, PREAMBLE_LEN)
    assert final_test[d].shape  == (TEST_SIZE, 2, PREAMBLE_LEN)
    np.save(os.path.join(OUTPUT_DIR, f"device_{d}_train.npy"), final_train[d])
    np.save(os.path.join(OUTPUT_DIR, f"device_{d}_test.npy"), final_test[d])
np.save(os.path.join(OUTPUT_DIR, "device_5_test.npy"), final_test[5])

meta = {
    "combo_name": COMBO_NAME,
    "shared_train_max": float(shared_train_max),
    "random_seed": RANDOM_SEED,
    "selected_indices": SELECTED_INDICES,
    "selected_files": selected_files,
    "device_macs": {i: f.replace('_pre.csv', '').replace('_', ':') for i, f in enumerate(selected_files)},
}
with open(os.path.join(OUTPUT_DIR, "preprocessing_meta.json"), "w") as f:
    json.dump(meta, f, indent=2)

print(f"\n[{COMBO_NAME}] Done. Output: {OUTPUT_DIR}")
print(f"Upload smorffi_processed_{COMBO_NAME}/ to Drive.")

import numpy as np
import pandas as pd
import os
import time

# ================================================================
# CONFIGURATION
# ================================================================
SMORFFI_DIR = "/media/aizen/787A62357A61F074/DBMS_proj/RFFI_Smorffi"
OUTPUT_DIR  = "/media/aizen/787A62357A61F074/smorffi_processed_v2"
os.makedirs(OUTPUT_DIR, exist_ok=True)

TRAIN_SIZE   = 700
TEST_SIZE    = 300
PREAMBLE_LEN = 288

RANDOM_SEED  = 42
np.random.seed(RANDOM_SEED)

LABELS = {0: 'Auth', 1: 'Auth', 2: 'Auth', 3: 'Auth', 4: 'Auth', 5: 'INTRUDER'}

# ================================================================
# STEP 1: NEW DEVICE SELECTION — different from the original
# [0, 20, 40, 60, 80, 110] combination used in every prior run.
# Spread across the 123-file sorted list, different indices.
# ================================================================
all_files = sorted([
    f for f in os.listdir(SMORFFI_DIR)
    if f.endswith('_pre.csv')
])
print(f"Total device files found: {len(all_files)}")

selected_indices = [10, 33, 55, 68, 90, 118]   # NEW combination
selected_files   = [all_files[i] for i in selected_indices]

print("\nSelected 6 devices (NEW combination):")
for i, f in enumerate(selected_files):
    mac = f.replace('_pre.csv', '').replace('_', ':')
    print(f"  Device {i}: {mac} [{LABELS[i]}]  (file: {f}, index: {selected_indices[i]})")

prefixes = set(f[:8] for f in selected_files)
print(f"\nPrefixes represented: {sorted(prefixes)}")
if len(prefixes) < 2:
    print("  WARNING: all selected devices share one MAC prefix — re-pick indices.")
else:
    print("  OK: selection spans multiple prefixes.")
print()

# ================================================================
# STEP 2: PARSER (unchanged — already validated on real data,
# 0 skipped rows, handles the split-token merge issue)
# ================================================================
def parse_preamble(preamble_str):
    cleaned = str(preamble_str).strip().replace('[', '').replace(']', '')
    tokens  = cleaned.split()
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
            I = p.real.astype(np.float32)
            Q = p.imag.astype(np.float32)
            windows.append(np.stack([I, Q], axis=0))
        except Exception:
            skipped += 1
    if skipped:
        print(f"    Warning: skipped {skipped} records")
    else:
        print(f"    All {len(windows)} records parsed successfully")
    return np.stack(windows, axis=0)   # (N, 2, 288)

# ================================================================
# STEP 3: LOAD ALL 6 DEVICES, SPLIT TRAIN/TEST — BEFORE normalizing
# ================================================================
print("Loading and splitting all 6 devices (raw, unnormalized)...")
raw_train, raw_test = {}, {}

for dev_label, filename in enumerate(selected_files):
    filepath = os.path.join(SMORFFI_DIR, filename)
    print(f"\nDevice {dev_label} ({filename}):")
    all_windows = load_device(filepath)

    if len(all_windows) < TRAIN_SIZE + TEST_SIZE:
        raise RuntimeError(f"Device {dev_label}: only {len(all_windows)} records, "
                            f"need {TRAIN_SIZE + TEST_SIZE}")

    idx = np.random.permutation(len(all_windows))
    all_windows = all_windows[idx]
    raw_train[dev_label] = all_windows[:TRAIN_SIZE]
    raw_test[dev_label]  = all_windows[TRAIN_SIZE:TRAIN_SIZE + TEST_SIZE]
    print(f"  Raw train: {raw_train[dev_label].shape}  Raw test: {raw_test[dev_label].shape}")

# ================================================================
# STEP 4: SHARED COHORT-WIDE NORMALIZATION — THE ACTUAL FIX
# ================================================================
# Previous versions gave every device its OWN independent train_max,
# which stretched every device to fill [-1,1] regardless of its true
# amplitude — erasing real inter-device amplitude differences (the
# exact signal that's supposed to help distinguish devices) and later
# causing every cross-device comparison (MMD, K-S) to be confounded
# by arbitrary per-device scale factors rather than genuine hardware
# fingerprint content.
#
# Fix: fit ONE scalar from the 5 AUTHORIZED devices' TRAIN data,
# combined. Apply that SAME scalar to every device — train and test,
# authorized and intruder alike. This mirrors a real deployment: a
# receiver has one fixed operating range calibrated from its enrolled
# devices; it does not get to re-scale incoming signals per-sender.
AUTH_DEVICES = [0, 1, 2, 3, 4]

auth_train_combined = np.concatenate([raw_train[d] for d in AUTH_DEVICES], axis=0)
shared_train_max = np.abs(auth_train_combined).max()
print(f"\nSHARED cohort train_max (from 5 Auth devices' combined train data): "
      f"{shared_train_max:.6f}")

def apply_shared_scale(windows, shared_max):
    normalized = (windows / shared_max).astype(np.float32)
    n_clipped = int(np.sum(np.abs(normalized) > 1.0))
    if n_clipped > 0:
        print(f"    Note: clipped {n_clipped} values exceeding [-1,1] "
              f"under shared scale")
        normalized = np.clip(normalized, -1.0, 1.0)
    return normalized

print("\nApplying shared scale to all 6 devices (train + test):")
final_train, final_test = {}, {}
for d in AUTH_DEVICES:
    final_train[d] = apply_shared_scale(raw_train[d], shared_train_max)
    final_test[d]  = apply_shared_scale(raw_test[d],  shared_train_max)
# Intruder: train data is discarded (never used), test data gets the
# SAME shared scale — a real receiver applies its one fixed scale to
# whatever it receives, regardless of sender identity.
final_test[5] = apply_shared_scale(raw_test[5], shared_train_max)

# ================================================================
# STEP 5: VERIFY AND SAVE
# ================================================================
print("\n" + "=" * 60)
print("FINAL VERIFICATION AND SAVE:")
total_mb = 0

for d in AUTH_DEVICES:
    assert final_train[d].shape == (TRAIN_SIZE, 2, PREAMBLE_LEN)
    assert final_test[d].shape  == (TEST_SIZE, 2, PREAMBLE_LEN)
    np.save(os.path.join(OUTPUT_DIR, f"device_{d}_train.npy"), final_train[d])
    np.save(os.path.join(OUTPUT_DIR, f"device_{d}_test.npy"),  final_test[d])

assert final_test[5].shape == (TEST_SIZE, 2, PREAMBLE_LEN)
np.save(os.path.join(OUTPUT_DIR, "device_5_test.npy"), final_test[5])

# Save the shared scale itself and the file mapping — no more copy-pasted
# numbers from print statements feeding into later notebook cells.
meta = {
    "shared_train_max": float(shared_train_max),
    "random_seed": RANDOM_SEED,
    "selected_indices": selected_indices,
    "selected_files": selected_files,
    "device_macs": {i: f.replace('_pre.csv', '').replace('_', ':')
                    for i, f in enumerate(selected_files)},
}
import json
with open(os.path.join(OUTPUT_DIR, "preprocessing_meta.json"), "w") as f:
    json.dump(meta, f, indent=2)

for i in range(6):
    for split in ['train', 'test']:
        if i == 5 and split == 'train':
            continue   # intruder train never generated — must not exist
        path = os.path.join(OUTPUT_DIR, f"device_{i}_{split}.npy")
        arr = np.load(path)
        size_mb = os.path.getsize(path) / (1024 ** 2)
        total_mb += size_mb
        role = "INTRUDER" if i == 5 else "Auth   "
        print(f"  device_{i}_{split} [{role}]: shape={arr.shape}  "
              f"max={arr.max():.4f}  min={arr.min():.4f}  size={size_mb:.1f}MB")

print(f"\nShared train_max saved to preprocessing_meta.json: {shared_train_max:.6f}")
print(f"Total size: {total_mb:.1f}MB")
print("\nAll files ready. Upload smorffi_processed_v2/ to Google Drive "
      "(including preprocessing_meta.json).")

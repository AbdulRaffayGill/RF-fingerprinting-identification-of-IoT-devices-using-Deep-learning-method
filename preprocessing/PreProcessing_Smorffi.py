import numpy as np
import pandas as pd
import os
import time
import re

# ================================================================
# CONFIGURATION
# ================================================================
SMORFFI_DIR = "/media/aizen/787A62357A61F074/DBMS_proj/RFFI_Smorffi"
OUTPUT_DIR  = "/media/aizen/787A62357A61F074/smorffi_processed"
os.makedirs(OUTPUT_DIR, exist_ok=True)

TRAIN_SIZE   = 700
TEST_SIZE    = 300
PREAMBLE_LEN = 288

LABELS = {0:'Auth', 1:'Auth', 2:'Auth', 3:'Auth', 4:'Auth', 5:'INTRUDER'}

# ================================================================
# STEP 1: SELECT FILES
# ================================================================
all_files = sorted([
    f for f in os.listdir(SMORFFI_DIR)
    if f.endswith('_pre.csv')
])

print(f"Total device files found: {len(all_files)}")

selected_indices = [0, 20, 40, 60, 80, 110]
selected_files   = [all_files[i] for i in selected_indices]

print("\nSelected 6 devices:")
for i, f in enumerate(selected_files):
    mac  = f.replace('_pre.csv', '').replace('_', ':')
    print(f"  Device {i}: {mac} [{LABELS[i]}]")
print()

# ================================================================
# STEP 2: CORRECTED PREAMBLE PARSER
# ================================================================
def parse_preamble(preamble_str):
    """
    Parse preamble string handling the split-token problem.

    Problem: some complex numbers have a space between real and
    imaginary parts e.g. "0.2147587 +1.52928218e-01j"
    This causes naive split() to produce two tokens for one sample.

    Fix: after splitting, detect when a token is purely real
    (no j suffix) and merge it with the next token which is
    purely imaginary (j suffix, no real part).

    This produces exactly 288 complex samples regardless of
    how many spaces appear in the original string.
    """
    cleaned = str(preamble_str).strip()
    cleaned = cleaned.replace('[', '').replace(']', '')
    tokens  = cleaned.split()

    samples = []
    i       = 0

    while i < len(tokens):
        token = tokens[i]

        # Check if this token has no imaginary part
        # A complete complex number always ends with 'j'
        if not token.endswith('j'):
            # This is a split real part — merge with next token
            if i + 1 < len(tokens) and tokens[i+1].endswith('j'):
                # Combine: real part + imaginary part
                combined = token + tokens[i+1]
                try:
                    samples.append(complex(combined))
                except ValueError:
                    pass
                i += 2   # consumed two tokens
            else:
                # Unexpected — skip
                i += 1
        else:
            # Normal complete complex number token
            try:
                samples.append(complex(token))
            except ValueError:
                pass
            i += 1

    return np.array(samples, dtype=np.complex128)

# ================================================================
# STEP 3: VERIFY PARSER ON BOTH FILE TYPES
# ================================================================
print("Verifying parser on both MAC prefix types...")

# Test on 24:d7:eb file
test_path_24 = os.path.join(SMORFFI_DIR, selected_files[0])
df_24        = pd.read_csv(test_path_24, header=0)

errors = 0
for row in range(min(10, len(df_24))):
    p = parse_preamble(df_24.iloc[row, 2])
    if len(p) != PREAMBLE_LEN:
        print(f"  Row {row}: got {len(p)} samples instead of {PREAMBLE_LEN}")
        errors += 1

if errors == 0:
    print(f"  24:d7:eb prefix: all 10 rows parsed to exactly {PREAMBLE_LEN} samples OK")

# Test on 78:21:84 file
test_path_78 = os.path.join(SMORFFI_DIR, selected_files[2])
df_78        = pd.read_csv(test_path_78, header=0)

errors = 0
for row in range(min(10, len(df_78))):
    p = parse_preamble(df_78.iloc[row, 2])
    if len(p) != PREAMBLE_LEN:
        print(f"  Row {row}: got {len(p)} samples instead of {PREAMBLE_LEN}")
        errors += 1

if errors == 0:
    print(f"  78:21:84 prefix: all 10 rows parsed to exactly {PREAMBLE_LEN} samples OK")

print()

# ================================================================
# STEP 4: LOAD ONE DEVICE FILE
# ================================================================
def load_device(filepath):
    """
    Load all preamble records from one CSV file.
    Returns: (N, 2, 288) float32 array
    """
    df      = pd.read_csv(filepath, header=0)
    windows = []
    skipped = 0

    for idx in range(len(df)):
        preamble_str = df.iloc[idx, 2]
        try:
            preamble = parse_preamble(preamble_str)

            if len(preamble) != PREAMBLE_LEN:
                skipped += 1
                continue

            I      = preamble.real.astype(np.float32)
            Q      = preamble.imag.astype(np.float32)
            window = np.stack([I, Q], axis=0)   # (2, 288)
            windows.append(window)

        except Exception as e:
            skipped += 1
            continue

    if skipped > 0:
        print(f"    Warning: skipped {skipped} records")
    else:
        print(f"    All {len(windows)} records parsed successfully")

    return np.stack(windows, axis=0)   # (N, 2, 288)

# ================================================================
# STEP 5: GLOBAL NORMALIZATION
# ================================================================
def global_normalize(windows):
    global_max = np.abs(windows).max()
    if global_max == 0:
        return windows
    return (windows / global_max).astype(np.float32)

# ================================================================
# STEP 6: MAIN PROCESSING LOOP
# ================================================================
print("Processing 6 selected devices...")
print("=" * 60)
start = time.time()

for dev_label, filename in enumerate(selected_files):
    filepath = os.path.join(SMORFFI_DIR, filename)
    mac      = filename.replace('_pre.csv', '').replace('_', ':')
    role     = LABELS[dev_label]

    print(f"\nDevice {dev_label} ({mac}) [{role}]:")

    # Load
    all_windows = load_device(filepath)
    print(f"  Loaded:  {all_windows.shape}  dtype={all_windows.dtype}")

    # Verify all 1000 loaded
    if len(all_windows) < TRAIN_SIZE + TEST_SIZE:
        print(f"  ERROR: only {len(all_windows)} records loaded, "
              f"need at least {TRAIN_SIZE + TEST_SIZE}")
        continue

    # Shuffle
    idx         = np.random.permutation(len(all_windows))
    all_windows = all_windows[idx]

    # Split
    train = all_windows[:TRAIN_SIZE]
    test  = all_windows[TRAIN_SIZE:TRAIN_SIZE + TEST_SIZE]

    # Global normalize
    train = global_normalize(train)
    test  = global_normalize(test)

    # Verify
    assert train.shape == (TRAIN_SIZE, 2, PREAMBLE_LEN)
    assert test.shape  == (TEST_SIZE,  2, PREAMBLE_LEN)
    assert train.max() <= 1.01
    assert test.max()  <= 1.01
    assert train.min() >= -1.01

    # Save
    np.save(os.path.join(OUTPUT_DIR, f"device_{dev_label}_train.npy"), train)
    np.save(os.path.join(OUTPUT_DIR, f"device_{dev_label}_test.npy"),  test)

    print(f"  Train:   {train.shape}  "
          f"max={train.max():.4f}  min={train.min():.4f}")
    print(f"  Test:    {test.shape}   "
          f"max={test.max():.4f}   min={test.min():.4f}")
    print(f"  Saved.")

# ================================================================
# STEP 7: FINAL VERIFICATION
# ================================================================
print("\n" + "=" * 60)
print("FINAL VERIFICATION:")
total_mb = 0

for dev_label in range(6):
    for split in ['train', 'test']:
        path    = os.path.join(OUTPUT_DIR,
                               f"device_{dev_label}_{split}.npy")
        arr     = np.load(path)
        size_mb = os.path.getsize(path) / (1024**2)
        total_mb += size_mb
        role    = "INTRUDER" if dev_label == 5 else "Auth   "
        print(f"  device_{dev_label}_{split} [{role}]: "
              f"shape={arr.shape}  "
              f"max={arr.max():.4f}  "
              f"min={arr.min():.4f}  "
              f"size={size_mb:.1f}MB")

elapsed = time.time() - start
print(f"\nTotal size: {total_mb:.1f}MB")
print(f"Time: {elapsed:.1f}s")
print(f"\nAll files ready. Upload smorffi_processed/ to Google Drive.")

import numpy as np
import os
import time

# ================================================================
# CONFIGURATION
# ================================================================
BASE_DIR   = "/media/aizen/787A62357A61F074/DBMS_proj/Oracle-rf/KRI-16Devices-RawData"
OUTPUT_DIR = "/media/aizen/787A62357A61F074/DBMS_proj/Oracle_data/processed_multiple devices/processed_multi"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 6 devices: 5 authorized + 1 intruder
DEVICES = {
    0: '3123D52',   # authorized
    1: '3123D54',   # authorized
    2: '3123D58',   # authorized
    3: '3123D64',   # authorized
    4: '3123D65',   # authorized
    5: '3123D70',   # intruder — never used in training
}

# All 11 distances — equivalent to paper's multi-SNR approach
DISTANCES = ['2ft','8ft','14ft','20ft','26ft','32ft',
             '38ft','44ft','50ft','56ft','62ft']

WINDOW_SIZE      = 128    # 128 IQ samples per training example
WINDOWS_PER_FILE = 2000   # windows sampled per distance per run
                           # 11 distances × 2000 = 22000 per device per run
                           # total dataset = 6 devices × 2 runs × 22000
                           #               = 264,000 windows
                           # each window = (2, 128) float32 = 1024 bytes
                           # total size ≈ 264,000 × 1024 = ~270MB

# ================================================================
# FUNCTIONS — each explained step by step
# ================================================================

def load_iq(base_dir, distance, device_id, run):
    """
    Load one .sigmf-data file and return raw complex128 array.
    Returns None if file does not exist.
    """
    fname = f"WiFi_air_X310_{device_id}_{distance}_run{run}.sigmf-data"
    fpath = os.path.join(base_dir, distance, fname)
    
    if not os.path.exists(fpath):
        return None
    
    # fromfile reads raw bytes and interprets as complex128
    # complex128 = 16 bytes per sample = 8 bytes I + 8 bytes Q
    raw = np.fromfile(fpath, dtype=np.complex128)
    return raw

def iq_to_windows(raw, window_size, n_windows_to_keep):
    """
    Convert raw complex IQ stream to windowed training examples.
    
    Input:  raw complex array of length N
    Output: float32 array of shape (n_windows_to_keep, 2, window_size)
    
    Steps:
    1. Separate real (I) and imaginary (Q) parts
    2. Calculate how many complete windows fit
    3. Trim to exact multiple of window_size
    4. Reshape into windows
    5. Stack I and Q as two channels
    6. Randomly sample n_windows_to_keep windows
    """
    # Step 1: separate I and Q
    # Convert to float32 — float64 (from complex128) is overkill
    # and doubles memory usage unnecessarily
    I = raw.real.astype(np.float32)
    Q = raw.imag.astype(np.float32)
    
    # Step 2: how many complete windows fit?
    n_complete = len(I) // window_size
    
    # Step 3: trim — discard leftover samples that don't fill a window
    I = I[:n_complete * window_size]
    Q = Q[:n_complete * window_size]
    
    # Step 4: reshape into windows
    # (N,) → (n_complete, window_size)
    I_windows = I.reshape(n_complete, window_size)
    Q_windows = Q.reshape(n_complete, window_size)
    
    # Step 5: stack I and Q as channels
    # (n_complete, window_size) × 2 → (n_complete, 2, window_size)
    windows = np.stack([I_windows, Q_windows], axis=1)
    
    # Step 6: randomly sample to keep only n_windows_to_keep
    # Random sampling is better than taking first N windows
    # because the signal has periodic structure — random sampling
    # ensures we get diverse examples across the full transmission
    if len(windows) > n_windows_to_keep:
        idx     = np.random.choice(len(windows), n_windows_to_keep,
                                   replace=False)
        windows = windows[idx]
    
    return windows

def global_normalize(windows):
    """
    Normalize entire array by single global maximum value.
    
    WHY GLOBAL: preserves amplitude relationships between windows
    WHY NOT PER-WINDOW: per-window destroys amplitude fingerprint
    
    After normalization all values are in [-1, 1]
    but windows still have DIFFERENT maximum values
    reflecting the original amplitude variation pattern
    which is part of the hardware fingerprint
    """
    global_max = np.abs(windows).max()
    
    if global_max == 0:
        return windows  # avoid division by zero
    
    return (windows / global_max).astype(np.float32)

# ================================================================
# MAIN PREPROCESSING LOOP
# ================================================================
print("ORACLE Preprocessing — 6 Devices × 11 Distances × 2 Runs")
print(f"Window size:        {WINDOW_SIZE} samples")
print(f"Windows per file:   {WINDOWS_PER_FILE}")
print(f"Expected per device per run: {len(DISTANCES) * WINDOWS_PER_FILE:,}")
print("=" * 60)

start_time = time.time()

for dev_label, dev_id in DEVICES.items():
    print(f"\nDevice {dev_label} ({dev_id}):")
    
    for run in [1, 2]:
        # Collect windows from all distances
        all_windows = []
        
        for dist in DISTANCES:
            # Load raw IQ
            raw = load_iq(BASE_DIR, dist, dev_id, run)
            
            if raw is None:
                print(f"  MISSING: {dev_id} {dist} run{run}")
                continue
            
            # Convert to windows
            windows = iq_to_windows(raw, WINDOW_SIZE, WINDOWS_PER_FILE)
            all_windows.append(windows)
        
        if not all_windows:
            print(f"  ERROR: no data found for run{run}")
            continue
        
        # Concatenate all distances together
        # Shape: (n_distances × WINDOWS_PER_FILE, 2, WINDOW_SIZE)
        combined = np.concatenate(all_windows, axis=0)
        
        # Shuffle so distances are fully mixed
        # Without shuffling, first 2000 windows are all 2ft,
        # next 2000 are all 8ft, etc.
        # The autoencoder would see batches of one distance at a time
        # which could cause it to learn distance rather than device fingerprint
        shuffle_idx = np.random.permutation(len(combined))
        combined    = combined[shuffle_idx]
        
        # Global normalize the entire concatenated array
        # This is done AFTER concatenation so the normalization
        # is consistent across all distances for this device+run
        combined = global_normalize(combined)
        
        # Verify
        assert combined.dtype == np.float32,    "Wrong dtype"
        assert combined.max() <= 1.0,           "Max exceeds 1.0"
        assert combined.min() >= -1.0,          "Min below -1.0"
        assert combined.shape[1] == 2,          "Wrong channels"
        assert combined.shape[2] == WINDOW_SIZE,"Wrong window size"
        
        # Save
        out_path = os.path.join(OUTPUT_DIR,
                                f"device_{dev_label}_run{run}.npy")
        np.save(out_path, combined)
        
        print(f"  run{run}: {combined.shape} "
              f"max={combined.max():.4f} "
              f"min={combined.min():.4f} "
              f"→ saved")

# ================================================================
# FINAL VERIFICATION
# ================================================================
print("\n" + "=" * 60)
print("VERIFICATION — All output files:")
total_mb = 0

for dev_label in range(6):
    for run in [1, 2]:
        path    = os.path.join(OUTPUT_DIR, f"device_{dev_label}_run{run}.npy")
        arr     = np.load(path)
        size_mb = os.path.getsize(path) / (1024**2)
        total_mb += size_mb
        
        # Check normalization is correct
        assert arr.max() <= 1.0,  f"device_{dev_label}_run{run} max > 1.0"
        assert arr.min() >= -1.0, f"device_{dev_label}_run{run} min < -1.0"
        assert arr.dtype == np.float32
        
        role = "INTRUDER" if dev_label == 5 else "Auth   "
        print(f"  device_{dev_label}_run{run} [{role}]: "
              f"shape={arr.shape} "
              f"max={arr.max():.4f} "
              f"min={arr.min():.4f} "
              f"size={size_mb:.1f}MB")

elapsed = time.time() - start_time
print(f"\nTotal size: {total_mb:.1f}MB")
print(f"Time taken: {elapsed:.1f}s")
print(f"\nOutput directory: {OUTPUT_DIR}")
print("Upload this folder to Google Drive before running Colab.")
print("=" * 60)

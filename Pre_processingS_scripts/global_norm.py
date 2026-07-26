import numpy as np

path = "/media/aizen/787A62357A61F074/DBMS_proj/Oracle-rf/KRI-16Devices-RawData/2ft/WiFi_air_X310_3123D52_2ft_run1.sigmf-data"
raw = np.fromfile(path, dtype=np.complex128)

I = raw.real.astype(np.float32)
Q = raw.imag.astype(np.float32)

WINDOW_SIZE = 128
n_windows   = len(I) // WINDOW_SIZE
I_windows   = I[:n_windows * WINDOW_SIZE].reshape(n_windows, WINDOW_SIZE)
Q_windows   = Q[:n_windows * WINDOW_SIZE].reshape(n_windows, WINDOW_SIZE)
windows     = np.stack([I_windows, Q_windows], axis=1)

print("=== WRONG METHOD: Per-window normalization ===")
print("Each window divided by its own maximum independently")
per_window_norm = windows.copy()
for i in range(len(windows)):
    max_val = np.abs(windows[i]).max()
    if max_val > 0:
        per_window_norm[i] = windows[i] / max_val

print(f"Window 0 max after per-window norm: {np.abs(per_window_norm[0]).max():.4f}")
print(f"Window 1 max after per-window norm: {np.abs(per_window_norm[1]).max():.4f}")
print(f"Window 2 max after per-window norm: {np.abs(per_window_norm[2]).max():.4f}")
print("All windows now have max=1.0 regardless of original amplitude")
print("PROBLEM: Amplitude differences between windows are DESTROYED")
print("The hardware fingerprint partly lives in amplitude variation patterns")
print("Per-window norm makes all windows look the same amplitude = fingerprint lost")
print()

print("=== CORRECT METHOD: Global normalization ===")
print("Entire file divided by single global maximum")
global_max  = np.abs(windows).max()
global_norm = windows / global_max

print(f"Global maximum value: {global_max:.6f}")
print(f"Window 0 max after global norm: {np.abs(global_norm[0]).max():.4f}")
print(f"Window 1 max after global norm: {np.abs(global_norm[1]).max():.4f}")
print(f"Window 2 max after global norm: {np.abs(global_norm[2]).max():.4f}")
print("Windows now have DIFFERENT max values — amplitude relationships PRESERVED")
print("Strong windows stay strong relative to weak windows")
print("Hardware fingerprint amplitude patterns are intact")
print()

# Show the difference matters
print("=== Why this matters for two different devices ===")
path_dev5 = "/media/aizen/787A62357A61F074/DBMS_proj/Oracle-rf/KRI-16Devices-RawData/2ft/WiFi_air_X310_3123D70_2ft_run1.sigmf-data"
raw5      = np.fromfile(path_dev5, dtype=np.complex128)

I5 = raw5.real.astype(np.float32)
Q5 = raw5.imag.astype(np.float32)
n5 = len(I5) // WINDOW_SIZE
I5_w = I5[:n5*WINDOW_SIZE].reshape(n5, WINDOW_SIZE)
Q5_w = Q5[:n5*WINDOW_SIZE].reshape(n5, WINDOW_SIZE)
windows5 = np.stack([I5_w, Q5_w], axis=1)

dev0_global = np.abs(windows).max()
dev5_global = np.abs(windows5).max()

print(f"Device 0 (authorized) global max: {dev0_global:.6f}")
print(f"Device 5 (intruder)   global max: {dev5_global:.6f}")
print(f"Ratio: {dev0_global/dev5_global:.4f}")
print("These differ — amplitude characteristic is part of the fingerprint")
print("Global norm preserves this, per-window norm destroys it")

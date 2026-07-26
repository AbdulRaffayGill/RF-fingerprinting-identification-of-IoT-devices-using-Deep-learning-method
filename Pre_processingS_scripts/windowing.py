import numpy as np

path = "/media/aizen/787A62357A61F074/DBMS_proj/Oracle-rf/KRI-16Devices-RawData/2ft/WiFi_air_X310_3123D52_2ft_run1.sigmf-data"
raw  = np.fromfile(path, dtype=np.complex128)

I = raw.real.astype(np.float32)
Q = raw.imag.astype(np.float32)

WINDOW_SIZE = 128

print(f"Total samples: {len(I):,}")
print(f"Window size:   {WINDOW_SIZE}")
print(f"Total windows: {len(I) // WINDOW_SIZE:,}")
print(f"Leftover samples (discarded): {len(I) % WINDOW_SIZE}")
print()

# Show what one window looks like
n_windows = len(I) // WINDOW_SIZE
I_trimmed = I[:n_windows * WINDOW_SIZE]
Q_trimmed = Q[:n_windows * WINDOW_SIZE]

# Reshape into windows
I_windows = I_trimmed.reshape(n_windows, WINDOW_SIZE)
Q_windows = Q_trimmed.reshape(n_windows, WINDOW_SIZE)

print(f"I_windows shape: {I_windows.shape}")
print(f"Q_windows shape: {Q_windows.shape}")

# Stack into (N, 2, 128)
windows = np.stack([I_windows, Q_windows], axis=1)
print(f"Stacked shape:   {windows.shape}")
print()
print("This means:")
print(f"  {windows.shape[0]} training examples")
print(f"  2 channels per example (channel 0 = I, channel 1 = Q)")
print(f"  {windows.shape[2]} time steps per example")
print()

# Show one window
print("Window 0, I channel (first 10 values):")
print(windows[0, 0, :10])
print("Window 0, Q channel (first 10 values):")
print(windows[0, 1, :10])
print()
print("Window 1, I channel (first 10 values):")
print(windows[1, 0, :10])
print("(Different values — different slice of the signal)")

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = "/media/aizen/787A62357A61F074/DBMS_proj/Oracle-rf/KRI-16Devices-RawData"
DEV  = "3123D52"

# Load same device at 2ft and 62ft
raw_2ft  = np.fromfile(f"{BASE}/2ft/WiFi_air_X310_{DEV}_2ft_run1.sigmf-data",  dtype=np.complex128)
raw_62ft = np.fromfile(f"{BASE}/62ft/WiFi_air_X310_{DEV}_62ft_run1.sigmf-data", dtype=np.complex128)

print(f"Device {DEV}:")
print(f"  2ft  amplitude: {np.abs(raw_2ft).mean():.6f}")
print(f"  62ft amplitude: {np.abs(raw_62ft).mean():.6f}")
print(f"  Amplitude ratio: {np.abs(raw_2ft).mean() / np.abs(raw_62ft).mean():.2f}x stronger at 2ft")

# Plot I channel for both distances
fig, axes = plt.subplots(2, 1, figsize=(12, 6))

axes[0].plot(raw_2ft.real[:500], color='steelblue', linewidth=0.8)
axes[0].set_title(f'Device {DEV} at 2ft — I channel (strong signal)')
axes[0].set_ylabel('Amplitude')
axes[0].grid(True, alpha=0.3)

axes[1].plot(raw_62ft.real[:500], color='red', linewidth=0.8)
axes[1].set_title(f'Device {DEV} at 62ft — I channel (weak signal, more noise)')
axes[1].set_ylabel('Amplitude')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('/tmp/distance_comparison.png', dpi=150)
print("Plot saved to /tmp/distance_comparison.png")
print("Open with: eog /tmp/distance_comparison.png")

# Continue in same file or new file
import numpy as np
import matplotlib
matplotlib.use('Agg')  # no display needed, saves to file
import matplotlib.pyplot as plt

path = "/media/aizen/787A62357A61F074/DBMS_proj/Oracle-rf/KRI-16Devices-RawData/2ft/WiFi_air_X310_3123D52_2ft_run1.sigmf-data"
raw  = np.fromfile(path, dtype=np.complex128)

# Separate into I and Q arrays
I = raw.real   # in-phase component
Q = raw.imag   # quadrature component

print(f"I array shape: {I.shape}")
print(f"Q array shape: {Q.shape}")
print(f"\nI statistics:")
print(f"  mean:  {I.mean():.6f}")
print(f"  std:   {I.std():.6f}")
print(f"  min:   {I.min():.6f}")
print(f"  max:   {I.max():.6f}")
print(f"\nQ statistics:")
print(f"  mean:  {Q.mean():.6f}")
print(f"  std:   {Q.std():.6f}")
print(f"  min:   {Q.min():.6f}")
print(f"  max:   {Q.max():.6f}")

# Plot first 500 samples of I and Q
fig, axes = plt.subplots(2, 1, figsize=(12, 6))

axes[0].plot(I[:500], color='steelblue', linewidth=0.8)
axes[0].set_title('I (In-phase) — First 500 samples — Device 3123D52 at 2ft')
axes[0].set_xlabel('Sample index')
axes[0].set_ylabel('Amplitude')
axes[0].grid(True, alpha=0.3)

axes[1].plot(Q[:500], color='darkorange', linewidth=0.8)
axes[1].set_title('Q (Quadrature) — First 500 samples — Device 3123D52 at 2ft')
axes[1].set_xlabel('Sample index')
axes[1].set_ylabel('Amplitude')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('/tmp/iq_raw.png', dpi=150)
print("\nPlot saved to /tmp/iq_raw.png")
print("Open with: eog /tmp/iq_raw.png")

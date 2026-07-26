import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = "/media/aizen/787A62357A61F074/DBMS_proj/Oracle-rf/KRI-16Devices-RawData"

# Load two different devices at same distance
dev0 = np.fromfile(f"{BASE}/2ft/WiFi_air_X310_3123D52_2ft_run1.sigmf-data", dtype=np.complex128)
dev5 = np.fromfile(f"{BASE}/2ft/WiFi_air_X310_3123D70_2ft_run1.sigmf-data", dtype=np.complex128)

print("Two different devices at same distance (2ft):")
print(f"  Dev0 (3123D52) amplitude: {np.abs(dev0).mean():.6f}")
print(f"  Dev5 (3123D70) amplitude: {np.abs(dev5).mean():.6f}")
print(f"\nDev0 I mean: {dev0.real.mean():.8f}")
print(f"Dev5 I mean: {dev5.real.mean():.8f}")
print(f"Dev0 Q mean: {dev0.imag.mean():.8f}")
print(f"Dev5 Q mean: {dev5.imag.mean():.8f}")

# The means differ slightly — this is DC offset, a hardware fingerprint
print(f"\nDC offset difference (I): {abs(dev0.real.mean() - dev5.real.mean()):.8f}")
print(f"DC offset difference (Q): {abs(dev0.imag.mean() - dev5.imag.mean()):.8f}")

# Constellation plot — shows IQ imbalance
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

n = 5000
axes[0].scatter(dev0.real[:n], dev0.imag[:n], s=0.5, alpha=0.3, color='steelblue')
axes[0].set_title('Device 0 (3123D52) — IQ Constellation')
axes[0].set_xlabel('I'); axes[0].set_ylabel('Q')
axes[0].set_aspect('equal'); axes[0].grid(True, alpha=0.3)

axes[1].scatter(dev5.real[:n], dev5.imag[:n], s=0.5, alpha=0.3, color='red')
axes[1].set_title('Device 5 (3123D70 — INTRUDER) — IQ Constellation')
axes[1].set_xlabel('I'); axes[1].set_ylabel('Q')
axes[1].set_aspect('equal'); axes[1].grid(True, alpha=0.3)

plt.suptitle('Same distance, same signal — different hardware fingerprints',
             fontweight='bold')
plt.tight_layout()
plt.savefig('/tmp/device_comparison.png', dpi=150)
print("\nPlot saved to /tmp/device_comparison.png")
print("Open with: eog /tmp/device_comparison.png")

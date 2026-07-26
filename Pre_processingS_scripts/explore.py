# save as explore.py and run with python3 explore.py
import numpy as np

path = "/media/aizen/787A62357A61F074/DBMS_proj/Oracle-rf/KRI-16Devices-RawData/2ft/WiFi_air_X310_3123D52_2ft_run1.sigmf-data"

# Load raw bytes as complex128
# complex128 = two 64-bit floats = (I value, Q value) per sample
raw = np.fromfile(path, dtype=np.complex128)

print(f"Total complex samples: {len(raw):,}")
print(f"Data type:             {raw.dtype}")
print(f"Memory size:           {raw.nbytes / 1024**2:.1f} MB")
print(f"\nFirst 5 samples (complex numbers):")
for i in range(5):
    print(f"  sample[{i}] = {raw[i].real:.6f} + {raw[i].imag:.6f}j")
print(f"\nReal part (I) range: {raw.real.min():.4f} to {raw.real.max():.4f}")
print(f"Imag part (Q) range: {raw.imag.min():.4f} to {raw.imag.max():.4f}")

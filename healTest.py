
import sys
import numpy as np
import healpy as hp

print("=" * 45)
print("PYTHON ENVIRONMENT TEST")
print("=" * 45)

# 1. Check Python version
print("\nPython version:")
print(sys.version)

# 2. Check interpreter location
print("\nPython executable:")
print(sys.executable)

# 3. Check NumPy
print("\nNumPy version:")
print(np.__version__)

# 4. Check healpy
print("\nHealpy version:")
print(hp.__version__)

# 5. Generate a HEALPix map
nside = 8
npix = hp.nside2npix(nside)

sky_map = np.zeros(npix)
sky_map[100] = 1.0

print("\nHEALPix test:")
print("NSIDE:", nside)
print("Number of pixels:", npix)
print("Pixel 100 value:", sky_map[100])

# 6. Convert pixel number to sky coordinates
theta, phi = hp.pix2ang(nside, 100)

print("\nPixel coordinates:")
print("Theta (degrees):", np.degrees(theta))
print("Phi (degrees):", np.degrees(phi))

print("\nSUCCESS: healpy is working!")
print("=" * 45)

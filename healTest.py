import healpy as hp
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import rotate

nside = 32
npix = hp.nside2npix(nside)

# Pixel coordinates
theta, phi = hp.pix2ang(nside, np.arange(npix))

source = np.zeros(np.shape(theta))
source[(np.abs(theta)<np.pi/2) &(theta>np.pi/2-0.05) & (phi==0.)]=1

class Vector3:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z

n = Vector3(np.sin(theta)*np.cos(phi),
            np.sin(theta)*np.sin(phi),
            np.cos(theta))
n_stack = np.stack([n.x, n.y, n.z], axis=-1)
f=375
freqs = np.logspace(0,3, 100)
#u1=np.array([-0.22389266154, 0.79983062746, 0.55690487831])
#v1=np.array([-0.91397805644, 0.02609403989, -0.40492342125])
x1=np.array([-2161414.92636, -3834695.17889, 4600350.22664])
#u2=np.array([-0.95457412153, -0.14158077340, -0.26218911324])
#v2=np.array([0.29774156894, -0.48791033647, -0.82054461286])
x2=np.array([-74276.04238, -5496283.71971, 3224257.01744])
c = 299792458.0
ORF1=np.exp(1j*np.pi*2*f*(np.dot(n_stack,x1)-np.dot(n_stack,x2))/c)
F1 = np.einsum("...i,...j",np.conjugate(ORF1), ORF1)
dirty_map1 = np.einsum("ij, j", F1, source)
hp.mollview(np.real(dirty_map1))
plt.show()
total_time=60*60*24
nr_of_steps=24*12
step_size=total_time/nr_of_steps
OM=2*np.pi/total_time
ORF3=np.zeros(np.shape(theta), dtype=complex)
x1_copy =np.ndarray.copy(x1)
x2_copy =np.ndarray.copy(x2)
for i in range(nr_of_steps):
    ORF3=ORF3+np.exp(1j*np.pi*2*f*(np.dot(n_stack,x1_copy)-np.dot(n_stack,x2_copy))/c)
    x1_copy= [x1_copy[0]*np.cos(OM*step_size)+x1_copy[1]*np.sin(OM*step_size),
              -x1_copy[0]*np.sin(OM*step_size)+x1_copy[1]*np.cos(OM*step_size),x1_copy[2]]
    x2_copy= [x2_copy[0]*np.cos(OM*step_size)+x2_copy[1]*np.sin(OM*step_size),
              -x2_copy[0]*np.sin(OM*step_size)+x2_copy[1]*np.cos(OM*step_size),x2_copy[2]]
F3 = np.einsum("...i,...j",np.conjugate(ORF3), ORF3)
dirty_map3 = np.einsum("ij, j", F3, source)
hp.mollview(np.real(dirty_map3))
plt.show()

ORF2=np.zeros(np.shape(theta), dtype=complex)
for f in freqs:
    ORF2 += np.exp(1j*np.pi*2*f*(np.dot(n_stack,x1)-np.dot(n_stack,x2))/c)
F2 = np.einsum("...i,...j",np.conjugate(ORF2), ORF2)
dirty_map2 = np.einsum("ij, j", F2, source)
hp.mollview(np.real(dirty_map2))
plt.show()
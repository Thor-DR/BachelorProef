import math

import numpy as np
import matplotlib.pyplot as plt
from classes import Detector
from classes import DetectorPairVec
from time import time
from main import interpolate_asd
#import healpy as hp
#from mpl_toolkits.basemap import Basemap

theta = np.radians(np.linspace(-90, 90, 500))[None, :]   # (1, 181)
phi   = np.radians(np.linspace(-180, 180, 500))[:, None]   # (360, 1)

ones = np.ones((500, 500))

class Vector3:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z   # each (360, 181) array

n = Vector3(np.sin(np.pi/2-theta)*np.cos(phi),
            np.sin(np.pi/2-theta)*np.sin(phi),
            np.cos(np.pi/2-theta)*ones)

l = Vector3(np.cos(np.pi/2-theta)*np.cos(phi),
            np.cos(np.pi/2-theta)*np.sin(phi),
            -np.sin(np.pi/2-theta)*ones)

m = Vector3(-np.sin(phi)*ones,
            np.cos(phi)*ones,
            np.zeros((500, 500)))
ln=m.x*n.x+m.y*n.y+m.z*n.z
print(np.size(ln))
print( ln)

# stack components: shape (360, 181, 3)
l_stack = np.stack([l.x, l.y, l.z], axis=-1)
M = np.stack([m.x, m.y, m.z], axis=-1)
print(np.size(M))

# e+_ab = l_a l_b - m_a m_b  -> shape (360, 181, 3, 3)
e_plus = np.einsum('...a,...b->...ab', l_stack, l_stack) - np.einsum('...a,...b->...ab', M, M)#check right contraction
# e_cross_ab = l_a m_b + m_a l_b  -> shape (360, 181, 3, 3)
e_cross = np.einsum('...a,...b->...ab', l_stack, M) + np.einsum('...a,...b->...ab', M, l_stack)
#do manualy for simple detector and sky direction loops?


H0=2.2*10**(-18)
RT_frequencies=np.linspace(1, 1000)
aligo_design ="C:/Users/Thor De Rouck/Documents/0FysicaUAntwerpen/BachelorProef/aligo.txt"
f_aligo_design, asd_aligo_design = np.transpose(np.loadtxt(aligo_design))
RT_asd=interpolate_asd(RT_frequencies,f_aligo_design,asd_aligo_design)
RT_psd=RT_asd**2
Omega_RT= (2 * np.pi ** 2 * RT_frequencies ** 3 * RT_psd) / (3 * H0 ** 2)

u1=np.array([-0.22389266154, 0.79983062746, 0.55690487831])
v1=np.array([-0.91397805644, 0.02609403989, -0.40492342125])
x1=np.array([-2161414.92636, -3834695.17889, 4600350.22664])
LIGOH=Detector(x1, u1, v1, RT_psd)
u2=np.array([-0.95457412153, -0.14158077340, -0.26218911324])
v2=np.array([0.29774156894, -0.48791033647, -0.82054461286])
x2=np.array([-74276.04238, -5496283.71971, 3224257.01744])
LIGOL=Detector(x2,u2,v2,RT_psd)
L_detector=4000
c = 299792458.0
freq=0
#freq=200

def T_rt(f, L, ndotu):
    """Eq. (5.27). ndotu has shape (360, 181)."""
    x = f * L / c                       # f L / c  (dimensionless)
    # np.sinc(y) = sin(pi y)/(pi y), so sinc(pi*x*(1+ndotu)) -> np.sinc(x*(1+ndotu))
    term1 = np.exp(-1j*np.pi*x*(1 - ndotu)) * np.sinc(x*(1 + ndotu))
    term2 = np.exp(+1j*np.pi*x*(1 + ndotu)) * np.sinc(x*(1 - ndotu))
    return (L/c) * np.exp(-2j*np.pi*x) * (term1 + term2)

def R_timing(f, L, u, v, N):
    """Eq. (5.30): R^ab_timing, shape (360, 181, 3, 3). u, v are unit 3-vectors."""
    u = np.asarray(u, float); v = np.asarray(v, float)
    print(u)
    Tu = T_rt(f, L, N @ u)              # (360, 181)
    print(np.size(Tu))
    Tv = T_rt(f, L, N @ v)
    uu = np.outer(u, u)                 # (3, 3)
    vv = np.outer(v, v)
    return 0.5 * (Tu[..., None, None]*uu - Tv[..., None, None]*vv)

n_stack = np.stack([n.x, n.y, n.z], axis=-1)
R_ab_H = R_timing(freq, L_detector, u1, v1, n_stack)
R_ab_L = R_timing(freq, L_detector, u2, v2, n_stack)

# Polarization response, Eq. (5.10): R^A = R^ab e^A_ab  -> shape (360, 181)
R_plus_H  = np.einsum('...ab,...ab->...', R_ab_H, e_plus)
R_cross_H = np.einsum('...ab,...ab->...', R_ab_H, e_cross)
R_plus_L  = np.einsum('...ab,...ab->...', R_ab_L, e_plus)
R_cross_L = np.einsum('...ab,...ab->...', R_ab_L, e_cross)

u = np.array([1., 0, 0]); v = np.array([0., 1, 0])
Rab_0 = 0.5*(np.outer(u,u) - np.outer(v,v))           # shape (3,3), no n dependence

Rp = np.einsum('ab,...ab->...', Rab_0, e_plus)    # real, signed
Rc = np.einsum('ab,...ab->...', Rab_0, e_cross)

fig = plt.figure(figsize=(10,5))
for k, (R, name) in enumerate([(Rp, '|R+|'), (Rc, '|Rx|')], 1):
    ax = fig.add_subplot(1, 2, k, projection='3d')
    A = np.abs(R)
    X, Y, Z = (A[..., None]*n_stack).transpose(2,0,1)
    ax.plot_surface(X, Y, Z, color='blue', edgecolor='yellow', linewidth=0.3)
    ax.set_box_aspect((1,1,1))
    ax.set_xlim(-1,1); ax.set_ylim(-1,1); ax.set_zlim(-1,1)
    ax.set_xlabel('X-axis'); ax.set_ylabel('Y-axis'); ax.set_zlabel('Z-axis')
    ax.set_title(name)
plt.show()

# Strain response, Eq. (5.31): divide by 2L/c
R_strain_plus_H = R_plus_H / (2 * L_detector / c)
R_strain_cross_H = R_cross_H / (2 * L_detector / c)
R_strain_H = np.sqrt(R_strain_plus_H ** 2 + R_strain_cross_H ** 2)
R_strain_plus_L = R_plus_L / (2 * L_detector / c)
R_strain_cross_L = R_cross_L / (2 * L_detector / c)
R_strain_L = np.sqrt(R_strain_plus_L ** 2 + R_strain_cross_L ** 2)
R_strain_T_0 = (R_strain_plus_H*np.conjugate(R_strain_plus_L)+R_strain_cross_H*np.conjugate(R_strain_cross_L))/2
R_strain_T=R_strain_T_0*np.exp(1j*np.pi*2*freq*(np.dot(n_stack,x1)-np.dot(n_stack,x2))/c)

# Source - https://stackoverflow.com/a/46069458
# Posted by ImportanceOfBeingErnest
# Retrieved 2026-11-18, License - CC BY-SA 3.0
N=500
lon = np.linspace(-np.pi, np.pi,500)
lat = np.linspace(-np.pi/2, np.pi/2,500)
lon= np.repeat(lon, N)
lat =np.tile(lat, N)


figH, (ax_H, ax_L) = plt.subplots(
    nrows=1,
    ncols=2,
    figsize=(14, 6),
    subplot_kw={'projection': 'mollweide'}
)

scH = ax_H.scatter(
    lon,
    lat,
    c=np.real(R_strain_H),
    cmap='turbo',
    s=10
)

ax_H.grid(True)
ax_H.set_title('R_Hanford')

figH.colorbar(
    scH,
    ax=[ax_H],
    label='Real strain',
    orientation='vertical',
    shrink=0.8
)


scL = ax_L.scatter(
    lon,
    lat,
    c=np.real(R_strain_L),
    cmap='turbo',
    s=10
)

ax_L.grid(True)
ax_L.set_title('R_Livinstone')

figH.colorbar(
    scL,
    ax=[ax_L],
    label='Real strain',
    orientation='vertical',
    shrink=0.8
)

plt.show()
figT, (ax_T_R, ax_T_I) = plt.subplots(
    nrows=1,
    ncols=2,
    figsize=(14, 6),
    subplot_kw={'projection': 'mollweide'}
)
scT_R = ax_T_R.scatter(
    lon,
    lat,
    c=np.real(R_strain_T),
    cmap='turbo',
    s=10
)
scT_I = ax_T_I.scatter(
    lon,
    lat,
    c=np.imag(R_strain_T),
    cmap='turbo',
    s=10
)
ax_T_R.grid(True)
ax_T_R.set_title('Ligo Real strain')
ax_T_I.grid(True)
ax_T_I.set_title('Ligo Imaginary strain')

figT.colorbar(
    scT_R,
    ax=[ax_T_R],
    label='Real strain',
    orientation='vertical',
    shrink=0.8
)
figT.colorbar(
    scT_I,
    ax=[ax_T_I],
    label='Real strain',
    orientation='vertical',
    shrink=0.8
)

plt.show()
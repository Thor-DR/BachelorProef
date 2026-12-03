import numpy as np
import matplotlib.pyplot as plt

th, ph = np.meshgrid(np.linspace(1e-3, np.pi-1e-3, 500),
                     np.linspace(0, 2*np.pi, 500), indexing='ij')
n = np.stack([np.sin(th)*np.cos(ph), np.sin(th)*np.sin(ph), np.cos(th)], -1)
l = np.stack([np.cos(th)*np.cos(ph), np.cos(th)*np.sin(ph), -np.sin(th)], -1)
m = np.stack([-np.sin(ph), np.cos(ph), np.zeros_like(ph)], -1)

e_plus  = np.einsum('...a,...b->...ab', l, l) - np.einsum('...a,...b->...ab', m, m)
e_cross = np.einsum('...a,...b->...ab', l, m) + np.einsum('...a,...b->...ab', m, l)

u = np.array([1., 0, 0]); v = np.array([0., 1, 0])
Rab_0 = 0.5*(np.outer(u,u) - np.outer(v,v))           # shape (3,3), no n dependence

Rp = np.einsum('ab,...ab->...', Rab_0, e_plus)    # real, signed
Rc = np.einsum('ab,...ab->...', Rab_0, e_cross)

fig = plt.figure(figsize=(10,5))
for k, (R, name) in enumerate([(Rp, '|R+|'), (Rc, '|Rx|')], 1):
    ax = fig.add_subplot(1, 2, k, projection='3d')
    A = np.abs(R)
    X, Y, Z = (A[..., None]*n).transpose(2,0,1)
    ax.plot_surface(X, Y, Z, color='blue', edgecolor='yellow', linewidth=0.3)
    ax.set_box_aspect((1,1,1))
    ax.set_xlim(-1,1); ax.set_ylim(-1,1); ax.set_zlim(-1,1)
    ax.set_xlabel('X-axis'); ax.set_ylabel('Y-axis'); ax.set_zlabel('Z-axis')
    ax.set_title(name)
plt.show()

# grid: longitude phi in [-pi, pi], latitude = pi/2 - theta
nphi, nth = 500, 500
lon = np.linspace(-np.pi, np.pi, nphi)
th  = np.linspace(0, np.pi, nth)
PH, TH = np.meshgrid(lon, th, indexing='ij')       # shape (360, 181)
LAT = np.pi/2 - TH

# basis vectors, Eq. (2.4)
n = np.stack([np.sin(TH)*np.cos(PH), np.sin(TH)*np.sin(PH),  np.cos(TH)], -1)
l = np.stack([np.cos(TH)*np.cos(PH), np.cos(TH)*np.sin(PH), -np.sin(TH)], -1)
m = np.stack([-np.sin(PH),           np.cos(PH),             np.zeros_like(PH)], -1)

e_plus  = np.einsum('...a,...b->...ab', l, l) - np.einsum('...a,...b->...ab', m, m)
e_cross = np.einsum('...a,...b->...ab', l, m) + np.einsum('...a,...b->...ab', m, l)

# detector tensor, arms along x and y, Eq. (5.32)
u, v = np.array([-0.22389266154, 0.79983062746, 0.55690487831]), np.array([-0.91397805644, 0.02609403989, -0.40492342125])
D = 0.5*(np.outer(u,u) - np.outer(v,v))

Rp = np.einsum('ab,...ab->...', D, e_plus)
Rc = np.einsum('ab,...ab->...', D, e_cross)

# checks against Eq. (8.76)
print(np.allclose(Rp,  0.5*(1+np.cos(TH)**2)*np.cos(2*PH)))
print(np.allclose(Rc, -np.cos(TH)*np.sin(2*PH)))
Rtot = np.sqrt(Rp**2 + Rc**2)
panels = [(Rp,   r'$R^+$',      'RdBu_r',  -1, 1),
          (Rc,   r'$R^\times$', 'RdBu_r',  -1, 1),
          (Rtot, r'$R_{total}$','turbo',    0, 1)]

fig = plt.figure(figsize=(18, 5))
for k, (R, name, cmap, vmin, vmax) in enumerate(panels, 1):
    ax = fig.add_subplot(1, 3, k, projection='mollweide')
    im = ax.pcolormesh(PH, LAT, R, cmap=cmap, vmin=vmin, vmax=vmax, shading='auto')
    ax.grid(True)
    ax.set_title(name)
    fig.colorbar(im, ax=ax, orientation='horizontal', pad=0.08, shrink=0.7)
plt.show()

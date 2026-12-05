#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LU3ME104 -- Projet numérique -- Projet : Equation des ondes 2D

L'objectif de ce script est de traiter l'équations des ondes en 2D sur un carré 
avec conditions aux limites périodiques et conditions initiales :
    
    u,tt - (u,xx + u,yy) = f pour (x,y) dans [0,1]x[0,1] et t>=0
    u(x=0,y,t) = u(x=1,y,t)    (continuité périodique en x)
    u(x,y=0,t) = u(x,y=1,t)    (continuité périodique en y)
    u(x,y,t=0) = u0(x,y)       (condition initiale sur la position)
    u,t(x,y,t=0) = v0(x,y)     (condition initiale sur la vitesse)

Le problème est discrétisé en espace sur un maillage régulier à NxN intervalles
0 = x_0, x_1, ... x_N = 1  et 0 = y_0, y_1, ... y_N = 1 
Les dérivées sont approchées par différences finies centrées. 
Une numérotation globale verticales par verticales est choisie.
 
On obtient un système d'équations aux dérivées ordinaires :
    
    U,tt(t) + A . U(t) = F(t) (avec CI)
  
Ce système est discrétisé en temps en utilisant également des différences finies
centrées en temps : on obtient le schéma explicite à deux pas dit "saute-mouton "
U(n+1) = [2I - dt**2 A] . U(n) - U(n-1) + dt**2 F(n)

Ce schéma est stable si la condition CFL est satifaite :

    dt < C h, avec C = 1/sqrt(2) ~~ 0.707 pour l'approximation d'ordre 4 en espace et d'ordre 2 en temps

Ce script traite le cas particulier f = 0, 
(mouvement induit uniquement par l'écart initial à l'équilibre)
Ci-dessous, on
 - construit une onde initiale sinusoïdale en 2D, avec ou sans obstacle central
 - discrétise l'équation des ondes (f = 0) en espace avec un schéma d'ordre 4 périodique
 - met en place le schéma saute-mouton 
 - visualise la propagation à des instants et des animations 2D
 - 

@author: Christian Souaid & Sebastien Du
@email: Christian.Souaid@etu.sorbonne-universite.fr & Sebastien.Du@etu.sorbonne-universite.fr
"""

#%%

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy.sparse import lil_matrix
#%% Paramètres principaux 
OBSTACLE = True   
N        = 50
h        = 1. / N
x        = np.linspace(0, 1., N + 1)
y        = x.copy()
M        = N - 1
Ntot     = M * M
print(f"N = {N}, h = {h:.3g}, points intérieurs = {Ntot}")



#%% Paramètres temporels 
CFL = 0.4
dt  = CFL * h
tf  = 0.8
Nt  = int(np.ceil(tf/dt)) + 1
print(f"dt = {dt:.3g}, Nt = {Nt}, tf ajusté = {(Nt-1)*dt:.3g}")

#%% Construction de la matrice A (ordre 4, périodique) 
"""construction du schéma spatiale d'ordre 4"""

def A(N):
    M    = N - 1               # nombre de points « intérieurs » par ligne
    total = M * M              # nombre total de points intérieurs
    h    = 1.0 / N             # pas d'espace
    coef = 1.0 / (12 * h * h)  # coefficient du stencil

    # On crée une matrice dense de zéros
    A = np.zeros((total, total))

    # Déplacements (di, dj) et poids w
    stencil = [
        ( 0,  0, -60),
        (-1,  0,  16), (1,  0,  16),
        ( 0, -1,  16), (0,  1,  16),
        (-2,  0,  -1), (2,  0,  -1),
        ( 0, -2,  -1), (0,  2,  -1)
    ]

    # Remplissage de la matrice
    for i in range(M):
        for j in range(M):
            k = i * M + j
            for di, dj, w in stencil:
                ii = (i + di) % M    # périodicité en i
                jj = (j + dj) % M    # périodicité en j
                k2 = ii * M + jj
                A[k, k2] += w * coef

    return A


    

#%% Conditions initiales (onde sinusoïdale verticale) 
def init_conditions(x,N):
    """
    Cette fonction extrait les points intérieurs de la grille x (en retirant les bords),
    calcule sin(4πx) et –4π cos(4πx) sur ces points, puis génère deux vecteurs u0 et v0
    en répliquant ces valeurs selon y pour remplir toute la grille 2D intérieure.
    """

    # 1) On extrait les points intérieurs
    Xi = x[1:-1]           
    M  = Xi.size           

    # 2) On calcule sin_vals et cos_vals (vecteurs de longueur M)
    sin_vals = np.sin(4 * np.pi * Xi)
    cos_vals = -4 * np.pi * np.cos(4 * np.pi * Xi)

    # 3) On construit u0 et v0 en bouclant sur la grille M×M
    u0_list = []
    v0_list = []
    for i in range(M):
        for j in range(M):
            u0_list.append(sin_vals[j])
            v0_list.append(cos_vals[j])

    # 4) Conversion en tableaux NumPy
    u0 = np.array(u0_list)   # shape (M*M,)
    v0 = np.array(v0_list)   # shape (M*M,)

    return u0, v0

# Appel de la fonction
u0, v0 = init_conditions(x,N)


#%% Schéma saut-de-mouton 2D sans obstacle
def U(N, tf, CFL):
    """Cette fonction calcule la solution numérique avec un schéma saute mouton  """
    h    = 1.0 / N
    dt   = CFL * h
    Nt   = int(np.ceil(tf / dt)) + 1
    M    = N - 1
    Ntot = M * M
    A1   = A(N)
    B    = 2 * np.eye(Ntot) + dt**2 * A1

    # Reconstruction de x et conditions initiales
    x = np.linspace(0, 1.0, N + 1)
    u0, v0 = init_conditions(x, N)

    U = np.zeros((Nt, Ntot))
    U[0] = u0
    U[1] = 0.5 * (B @ U[0]) + dt * v0

    for n in range(1, Nt-1):
        U[n+1] = B @ U[n] - U[n-1]

    return U

#%% Schéma saut-de-mouton 2D + obstacle
def U_obstacle(N, tf, CFL):
    """
    Schéma saut-de-mouton 2D : U est la solution numérique dans laquelle on remplace par 0 les valeurs aux indices choisis pour créer un obstacle (en gros sous-matrice rempris de zero) entouré de conditions de Dirichlet
    pour les effets de reflexion .
    N (int) : nombre de points par côté (avec bords).
    Retour : U (ndarray, shape (Nt, Ntot)) – évolution temporelle de l’onde."""
    h    = 1. / N
    dt   = CFL * h
    Nt   = int(np.ceil(tf/dt)) + 1
    M    = N - 1
    Ntot = M * M
    A1   = A(N)
    B    = 2*np.eye(Ntot) + dt**2 * A1

    # --- reconstruction de x + conditions initiales ---
    x = np.linspace(0, 1., N + 1)
    u0, v0 = init_conditions(x, N)

    # Centre de l'obstacle
    oc = N // 5
    s  = 1
    i_min = max(1, oc - s)
    i_max = min(N - 1, oc + s)

    j_min = max(1, oc - s)
    j_max = min(N - 1, oc + s)

# Liste vide pour stocker les indices linéaires
    OBS_IDX = []

# Parcours explicite des i et j
    for i in range(i_min, i_max + 1):
        for j in range(j_min, j_max + 1):
        # Pour passer d’une paire (i,j) à l’indice dans le vecteur de
        # longueur M*M (ordre par lignes), on fait :
        #   index = (i-1)*M + (j-1)
            lin_idx = (i - 1) * M + (j - 1)
            OBS_IDX.append(lin_idx)

    print("Indices de l'obstacle :", OBS_IDX)


    # Préparation du tableau de solution U
    U = np.zeros((Nt, Ntot))
    # Conditions initiales
    U[0] = u0
    U[1] = 0.5 * (B @ U[0]) + dt * v0
    # Condtion de dirichlet autour du carré 
    if OBSTACLE:
        U[0,  OBS_IDX] = 0
        U[1,  OBS_IDX] = 0

    # Boucle temporelle
    for n in range(1, Nt-1):
        U[n+1] = B @ U[n] - U[n-1]
        if OBSTACLE:                     #Condition dirichlet
            U[n+1, OBS_IDX] = 0     
    return U






#%% Instantanés statiques (t=0, t=tf) 
"""Capture la simulation à l'instant initial et final """
fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12, 5))
Us = U(N,tf,CFL)
# Instantané initial (t = 0)
im0 = ax0.imshow(
    Us[0].reshape(M, M),
    extent=[x[1], x[-2], y[1], y[-2]],
    origin='lower', cmap='plasma'
)
ax0.set_title(r't = 0.00 s, $N = 50$, $h = 0.2$, $\delta t = 0.008$')
ax0.axis('off')

# Instantané final (t = tf)
im1 = ax1.imshow(
    Us[-1].reshape(M, M),
    extent=[x[1], x[-2], y[1], y[-2]],
    origin='lower', cmap='plasma'
)
ax1.set_title(rf't = {tf:.2f} s, $N = 50$, $h = 0.2$, $\delta t = 0.008$')
ax1.axis('off')
# Colorbar dédiée à l'axe 1
fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04, label='Amplitude')

plt.tight_layout()
plt.show()


#%% Animation 2-D 
""" Lance l'animation sans obastacle"""
fig, ax = plt.subplots(figsize=(6, 4))
# Reformate Uo pour obtenir (temps, y, x)
Uresh = Us.reshape(Nt, M, M)

img = ax.imshow(
    Uresh[0],
    extent=[x[1], x[-2], y[1], y[-2]],
    origin='lower', cmap='plasma'
)
plt.colorbar(img, ax=ax, label='Amplitude')
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_title(f'Propagation des Vagues 2D (sans obstacle'')')

def update(frame):
    data = Uresh[frame]
    img.set_data(data)
    img.set_clim(vmin=data.min(), vmax=data.max())
    ax.set_title(
    f"Animation : Propagation libre d'onde\n"
    f"Solutions initiale et finale pour N = 50, h = 0.2, delta t = 0.008\n"
    f"(Animation avec repeat = True)\n"
    f"t = {frame * dt:.2f} s"
)


    return [img]

ani = FuncAnimation(fig, update, frames=Nt, interval=50, blit=False, repeat=True)

plt.tight_layout()
plt.show()


#%% Instantanés statiques (t=0, t=tf) + obstacle
"""On recapture comme précédemment mais avec l'obstacle inclus"""
fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12, 5))
Uo = U_obstacle(N,tf,CFL)
# Instantané initial (t = 0)
im0 = ax0.imshow(
    Uo[0].reshape(M, M),
    extent=[x[1], x[-2], y[1], y[-2]],
    origin='lower', cmap='plasma'
)
ax0.set_title(r't = 0.00 s, $N = 50$, $h = 0.2$, $\delta t = 0.008$')
ax0.axis('off')

# Instantané final (t = tf)
im1 = ax1.imshow(
    Uo[-1].reshape(M, M),
    extent=[x[1], x[-2], y[1], y[-2]],
    origin='lower', cmap='plasma'
)
ax1.set_title(rf't = {tf:.2f} s, $N = 50$, $h = 0.2$, $\delta t = 0.008$')
ax1.axis('off')
# Colorbar dédiée à l'axe 1
fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04, label='Amplitude')

plt.tight_layout()
plt.show()

#%% Animation 2-D + obstacle
"""On relance l'animation avec l'obstacle"""
fig, ax = plt.subplots(figsize=(6, 4))
# Reformate Uo pour obtenir (temps, y, x)
Uresh = Uo.reshape(Nt, M, M)

img = ax.imshow(
    Uresh[0],
    extent=[x[1], x[-2], y[1], y[-2]],
    origin='lower', cmap='plasma')

plt.colorbar(img, ax=ax, label='Amplitude')
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_title(f'Propagation des Vagues 2D (OBSTACLE={OBSTACLE})')

def update(frame):
    data = Uresh[frame]
    img.set_data(data)
    img.set_clim(vmin=data.min(), vmax=data.max())
    ax.set_title(
    f"Animation : Propagation d'onde avec un obstacle\n"
    f"Solutions initiale et finale pour N = 50, h = 0.2, delta t = 0.008\n"
    f"(Animation avec repeat = True)\n"
    f"t = {frame * dt:.2f} s"
)
    return [img]

ani = FuncAnimation(fig, update, frames=Nt, interval=50, blit=False, repeat=True)

plt.tight_layout()
plt.show()

#%% Calcul de l'erreur
# Paramètres
tf=0.50
N_valeurs = np.array([10,40,50,60,70,80,90,100])       
err1 = []
for N1 in N_valeurs:
    Uc  = U(N1, tf, CFL)
    Err = np.linalg.norm(Uc[-1,:] - Uc[0,:]) / np.linalg.norm(Uc[0,:])
    err1.append(Err)
    print(f"N={N1} → Err={Err:.2e}")

h_vals = 1.0 / N_valeurs

# Estimation de l’ordre p
pente, _ = np.polyfit(np.log(h_vals), np.log(err1), 1)

# Tracé
plt.loglog(h_vals, err1, 'o-', label=f'Ordre ≃ {pente:.2f}')
plt.xlabel('h')
plt.ylabel('Erreur relative')
plt.grid(True, which='both', ls='--')
plt.legend()
plt.title('Convergence globale (ordre 2 attendu)')
plt.show()


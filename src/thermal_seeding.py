"""Ohmic Langevin forcing projected onto a force-free tearing eigenmode.

The scalar local-equilibrium resistivity model is shared with forcefree_tearing.
Electric-noise heating is correlated with induction noise by energy conservation.
This is a conditional MHD noise contribution, not an observed solar spectrum.
"""
import numpy as np
from scipy.sparse.linalg import eigs
from scipy.special import erf
from forcefree_tearing import make_forcefree
from tearing_modes import growing_mode
MU0=4*np.pi*1e-7
KB=1.380649e-23
MP=1.67262192369e-27
QE=1.602176634e-19

def thermodynamics(rho=1e-12,vA=1e6,beta=.02):
    B=vA*np.sqrt(MU0*rho)
    T=beta*MP*vA*vA/(4*KB) # fully ionized H, Te=Ti
    Te=KB*T/QE
    ne_cm3=rho/MP/1e6
    lnL=24-np.log(np.sqrt(ne_cm3)/Te) if Te>10 else 23-np.log(np.sqrt(ne_cm3)/Te**1.5)
    # NRL transverse Spitzer coefficient; used only as a scalar comparison.
    eta_perp=1.03e-4*lnL/Te**1.5/MU0
    di=np.sqrt(MP/(MU0*(rho/MP)*QE**2))
    return dict(rho_kg_m3=rho,vA_m_s=vA,beta=beta,B_T=B,T_K=T,
                Te_eV=Te,lnLambda=lnL,eta_perp_m2_s=eta_perp,ion_skin_depth_m=di)

def mode_noise(a,n_y,eta=1.,N=4801,L=1e8,H=1e8,Lz=1e8,Q=1000,beta=.02,
               rho=1e-12,vA=1e6):
    phys=thermodynamics(rho,vA,beta)
    k=n_y*np.pi*a/H;S=a*vA/eta;ta=a/vA
    wg=np.pi*np.sqrt(1+(5/3)*beta/2)
    m=make_forcefree(k,S,N=N,beta=beta,drag=wg/(2*Q)*a/L,xmax=20/k)
    lam,q,meta=growing_mode(m);lam=float(lam.real)
    _,vec=eigs(m["L"].T,k=1,sigma=.97*lam,tol=2e-8)
    left=vec[:,0].real;left/=left@q.real
    lp,lu,lv,lw,lz,lh=np.split(left,6)
    sv=(-1)**(n_y+1)/k
    C=float((lz@(k*m["Z"]))*lam*sv/(lam*(lam+2*m["drag"])+(5/3)*beta/2*k*k))
    # Cell-averaged electric noise has variance inversely proportional to dx.
    widths=np.gradient(m["x"])
    gx=k*lz
    gy=-m["D1"].T@lz-(2/3)*m["Zp"]*lh
    gz=-lp+(2/3)*m["Bp"]*lh
    density=(gx*gx+gy*gy+gz*gz)/widths
    norm=float(np.sum(density))
    noheat=float(np.sum((gx*gx+(m["D1"].T@lz)**2+lp*lp)/widths))
    theta=2*MU0*KB*phys["T_K"]/(phys["B_T"]**2*a*(2*H)*Lz)
    D=theta/S*norm
    std=np.sqrt(D/lam);bound_per_h=abs(C)*lam
    ratio=bound_per_h*1e-17/std
    delta=(lam/(S*k*k))**.25*a
    idx=np.argsort(abs(m["x"]));cum=np.cumsum(density[idx])/norm
    x99=float(abs(m["x"][idx[np.searchsorted(cum,.99)]])*a)
    return dict(a_m=a,n_y=n_y,ka=k,eta_m2_s=eta,S_a=S,N=N,Q=Q,L_m=L,
                H_m=H,Lz_m=Lz,**phys,lambda_a=lam,gamma_per_s=lam/ta,C=C,
                noise_norm=norm,noise_norm_without_correlated_heating=noheat,theta=theta,
                diffusion_D=D,effective_seed_std=std,GW_seed_bound_per_h=bound_per_h,
                GW_to_thermal_bound_at_h1e17=ratio,
                h_for_seed_ratio_one=std/bound_per_h,
                postwave_single_mode_TV_bound_at_h1e17=float(erf(ratio/(2*np.sqrt(2)))),
                inner_layer_estimate_m=delta,noise_projection_radius99_m=x99,
                eigenmode=meta)

def finite_time_ratio(row,duration_s,h=1e-17):
    """Zero-endpoint compact pulse, zero initial mode, common fixed operator."""
    return (h/row["h_for_seed_ratio_one"]*
            np.sqrt(np.tanh(.5*row["gamma_per_s"]*np.asarray(duration_s))))

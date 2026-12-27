"""Proper-frame compressive response of a pressure-balanced Harris sheet.

B_y=B_inf*tanh(x/a), uniform rho, gamma_ad=5/3,
p=p_inf+(B_inf²-B_y²)/(2mu0).
rho*xi_tt = d_x[(gamma_ad*p+B_y²/mu0)*d_x xi] + rho*hddot*x/2.
Coordinates below are normalized by outer half-width L and v_A.
Odd displacement: xi(0)=xi(L)=0. This mode changes J_z, not field topology.
"""
import numpy as np
from scipy.linalg import solve_banded
from scipy.sparse import diags
from scipy.sparse.linalg import eigsh

def make_sheet(a_over_L=.01,beta=.02,N=2049,uniform=False,force_free=False):
    alpha=max(2.,np.log(1/a_over_L))
    u=np.linspace(0,1,N)
    x=np.sinh(alpha*u)/np.sinh(alpha)
    h=np.diff(x); xf=.5*(x[:-1]+x[1:])
    gad=5/3
    kap=np.ones(N-1) if uniform else gad*beta/2+gad/2+(1-gad/2)*np.tanh(xf/a_over_L)**2
    if force_free: kap=np.full(N-1,1+gad*beta/2)
    conduct=kap/h
    mass=.5*(h[:-1]+h[1:])
    diag=conduct[:-1]+conduct[1:]
    off=-conduct[1:-1]
    symdiag=diag/mass; symoff=off/np.sqrt(mass[:-1]*mass[1:])
    K=diags([off,diag,off],[-1,0,1],format="csc")
    M=diags(mass,format="csc")
    lam=eigsh(K,k=1,M=M,sigma=0,which="LM",return_eigenvectors=False)[0]
    return {"x":x,"mass":mass,"diag":diag,"off":off,"omega1":np.sqrt(lam),
            "a_over_L":a_over_L,"beta":beta,"N":N}

def response(omega,Q,sheet):
    x=sheet["x"]; m=sheet["mass"];d=sheet["diag"];off=sheet["off"]
    gamma=sheet["omega1"]/(2*Q)
    band=np.zeros((3,len(m)),dtype=complex)
    band[1]=d-(omega**2+2j*gamma*omega)*m
    band[0,1:]=off;band[2,:-1]=off
    rhs=-.5*omega**2*m*x[1:-1]
    y=solve_banded((1,1),band,rhs)
    x1,x2=x[1:3]
    slope=(x2*x2*y[0]-x1*x1*y[1])/(x1*x2*(x2-x1))
    # At x=0: d(delta B)/dx = -2 B'_0 xi'_0.
    return {"current_over_h":-2*slope,"compression_over_h":-slope,
            "xi_over_Lh":np.r_[0,y,0]}

def uniform_exact_current(omega,Q,omega1=np.pi):
    gamma=omega1/(2*Q)
    om2=omega**2+2j*gamma*omega
    q=np.sqrt(om2)
    return -omega**2/om2*(1-q/np.sin(q))


def modal_basis(sheet,n_modes=48):
    d=sheet["diag"];o=sheet["off"];m=sheet["mass"];x=sheet["x"]
    K=diags([o,d,o],[-1,0,1],format="csc"); M=diags(m,format="csc")
    values,V=eigsh(K,k=n_modes,M=M,sigma=0,which="LM")
    order=np.argsort(values); values=values[order];V=V[:,order]
    ell=V.T@(m*x[1:-1])
    x1,x2=x[1:3]
    slope=(x2*x2*V[0]-x1*x1*V[1])/(x1*x2*(x2-x1))
    return values,slope*ell

def finite_packet_current(sheet,Q,tau_s=3600.,L_m=1e8,vA_m_s=1e6,n_modes=48):
    from physics import packet
    vals,coupling=modal_basis(sheet,n_modes)
    ta=L_m/vA_m_s; omega1=np.sqrt(vals[0]); gamma=omega1/(2*Q)
    tau=tau_s/ta; f=omega1/(2*np.pi)
    duration=12*tau+20/gamma
    target_dt=(1/f)/32
    N=2**int(np.ceil(np.log2(duration/target_dt)))
    t=np.arange(N)*duration/N-6*tau
    h=packet(t,f,tau)[0]
    w=2*np.pi*np.fft.rfftfreq(N,duration/N)
    H=np.zeros(len(w),dtype=complex)
    # NumPy inverse Fourier uses exp(+iwt), so the damping sign is +i.
    for lam,c in zip(vals,coupling): H+=w*w*c/(lam-w*w+2j*gamma*w)
    current=np.fft.irfft(H*np.fft.rfft(h),n=N)
    return t*ta,h,current,vals,coupling

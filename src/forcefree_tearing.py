"""Compressible resistive tearing of a force-free Harris sheet.

B=(0,tanh x,sech x), p=beta/2, rho=1. State:
q=(psi,u_x,v,w,b_z,p1), u_y=i*v and u_z=i*w.
An equilibrium heat sink and electric field maintain the unperturbed sheet.
Perturbed Ohmic heating is retained; transport coefficients are constant.
"""
import numpy as np
from scipy.sparse import diags,bmat,csc_matrix,eye
from scipy.sparse.linalg import spsolve
from tearing_modes import operators
from tearing_response import background

def make_forcefree(k,S,N=2401,beta=.02,drag=0.,xmax=None):
    m=operators(k,S,N=N,beta=beta,drag=drag,xmax=xmax)
    x=m["x"];D1=m["D1"];D2=m["D2"];B=m["B"];Bp=m["Bp"]
    Z=1/np.cosh(np.clip(x,-700,700)); Zp=-B*Z
    p=np.full_like(B,.5*beta);pp=np.zeros_like(B)
    d=lambda v:diags(v,format="csc")
    zero=csc_matrix(D1.shape);I=diags(np.ones(len(B)),format="csc")
    heat=2*(2/3)/S
    L=bmat([
     [D2/S,d(B),zero,zero,zero,zero],
     [d(B)@D2+d(Bp)@D1,-2*drag*I,zero,zero,-d(Z)@D1-d(Zp),-D1],
     [d(k*Bp),zero,-2*drag*I,zero,-d(k*Z),-k*I],
     [d(k*Zp),zero,zero,-2*drag*I,d(k*B),zero],
     [zero,-d(Zp)-d(Z)@D1,d(k*Z),-d(k*B),D2/S,zero],
     [-heat*d(Bp)@D2,-(5/3)*d(p)@D1,d((5/3)*p*k),zero,heat*d(Zp)@D1,zero]
    ],format="csc")
    m.update({"L":L,"p":p,"pp":pp,"Z":Z,"Zp":Zp,"kind":"force_free"})
    return m

def forcefree_forcing(model,lam,q,bg):
    psi,u,v,w,z,p1=np.split(q,6)
    D1=model["D1"];D2=model["D2"];k=model["k"];S=model["S"]
    div=D1@u-k*v;r0=-div/lam
    dpsi=bg["b"]*u-bg["U"]*(D1@psi)
    du=-bg["U"]*(D1@u)-bg["Up"]*u+bg["b"]*(D2@psi)+bg["bp"]*(D1@psi)
    du-=bg["bz"]*(D1@z)+bg["bzp"]*z+bg["R"]*(lam+2*model["drag"])*u+r0*bg["F0"]
    dv=-bg["U"]*(D1@v)+k*(bg["bp"]*psi-bg["bz"]*z)-bg["R"]*(lam+2*model["drag"])*v
    dw=-bg["U"]*(D1@w)+k*(bg["b"]*z+bg["bzp"]*psi)-bg["R"]*(lam+2*model["drag"])*w
    dz=-bg["U"]*(D1@z)-bg["Up"]*z-k*bg["b"]*w-u*bg["bzp"]-bg["bz"]*div
    dp=-bg["U"]*(D1@p1)-u*bg["Pp"]-(5/3)*bg["P"]*div-(5/3)*p1*bg["Up"]
    dp+=2*(2/3)/S*(bg["bzp"]*(D1@z)-bg["bp"]*(D2@psi))
    return np.r_[dpsi,du,dv,dw,dz,dp]

def transfer_forcefree(omega_global,Q,sheet,model,lam,q,a_over_L):
    bg=background(omega_global,Q,sheet,model,a_over_L=a_over_L)
    source=forcefree_forcing(model,lam,q,bg)
    mat=(lam-1j*bg["omega"])*eye(len(q),format="csc")-model["L"]
    r=spsolve(mat,source)
    return r[np.argmin(abs(model["x"]))],bg["current_over_h"]

"""Linear compressible resistive Harris-sheet eigenproblem.

Units: a, v_A(infinity), density=1, magnetic permeability=1.
Perturbations exp(i*k*y): q=(psi,u_x,v,p1), u_y=i*v,
b_x=i*k*psi, b_y=-d_x psi.
The equilibrium is externally maintained against slow resistive diffusion.
No background flow, guide field, viscosity, conduction or Hall terms.
"""
import numpy as np
from scipy.sparse import diags,bmat,csc_matrix
from scipy.sparse.linalg import eigs

def rates(k,S):
    dp=2*(1/k-k)
    small=.55*S**(-.6)*k**.4*dp**.8
    large=S**(-1/3)*k**(2/3)
    return small*large/(small+large)

def operators(k,S,N=2401,beta=.02,xmax=None,drag=0.,ohmic_heating=True):
    if xmax is None: xmax=max(20.,10/k)
    alpha=np.log(4*xmax/(S**(-.25)))
    t=np.linspace(-1,1,N)
    x=xmax*np.sinh(alpha*t)/np.sinh(alpha)
    hm=x[1:-1]-x[:-2]; hp=x[2:]-x[1:-1]
    lo=-hp/(hm*(hm+hp)); mid=(hp-hm)/(hm*hp); hi=hm/(hp*(hm+hp))
    D1=diags([lo[1:],mid,hi[:-1]],[-1,0,1],format="csc")
    dlo=2/(hm*(hm+hp));dmid=-2/(hm*hp);dhi=2/(hp*(hm+hp))
    D2=diags([dlo[1:],dmid-k*k,dhi[:-1]],[-1,0,1],format="csc")
    z=x[1:-1];B=np.tanh(z);Bp=1-B*B
    p=.5*beta+.5*(1-B*B);pp=-B*Bp
    d=lambda a:diags(a,format="csc")
    zero=csc_matrix(D1.shape); I=diags(np.ones(len(z)),format="csc")
    L=bmat([[D2/S,d(B),zero,zero],
            [d(B)@D2+d(Bp)@D1,-2*drag*I,zero,-D1],
            [d(k*Bp),zero,-2*drag*I,-k*I],
            [(-2*(2/3)/S*d(Bp)@D2 if ohmic_heating else zero),-d(pp)-(5/3)*d(p)@D1,d((5/3)*p*k),zero]],format="csc")
    return {"L":L,"x":z,"D1":D1,"D2":D2,"B":B,"Bp":Bp,"p":p,"pp":pp,
            "k":k,"S":S,"N":N,"xmax":xmax,"drag":drag,"ohmic_heating":ohmic_heating}

def growing_mode(model, shift_factor=1.):
    estimate=rates(model["k"],model["S"])
    values,vecs=eigs(model["L"],k=1,sigma=estimate*shift_factor,tol=2e-8,maxiter=300)
    # Positive real mode, even psi and odd u_x, closest to the asymptotic tearing rate.
    n=len(model["x"]); scores=[]
    for i,lam in enumerate(values):
        q=vecs[:,i];psi=q[:n];ux=q[n:2*n]
        parity=np.linalg.norm(psi-psi[::-1])/np.linalg.norm(psi)
        parity+=np.linalg.norm(ux+ux[::-1])/max(np.linalg.norm(ux),1e-30)
        scores.append(parity+abs(lam.imag)/estimate+(10 if lam.real<=0 else 0))
    idx=int(np.argmin(scores));lam=values[idx];q=vecs[:,idx]
    q=q/q[np.argmin(abs(model["x"]))]
    residual=np.linalg.norm(model["L"]@q-lam*q)/np.linalg.norm(q)
    return lam,q,{"estimate":estimate,"eigenvalues":[[float(v.real),float(v.imag)] for v in values],
                  "parity_score":float(scores[idx]),"absolute_residual":float(residual)}

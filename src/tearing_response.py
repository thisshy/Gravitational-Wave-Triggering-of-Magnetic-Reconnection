"""First-order magnetic-flux response of a growing tearing eigenmode.

q0(t)=exp(lambda*t)*v. For an externally driven weak 1D compression,
r=delta q/exp(lambda*t) obeys r_t=(L0-lambda*I)r+delta L(t)*v.
A frequency-domain resolvent retains the finite-frequency mode dynamics:
no instantaneous tearing-growth-rate approximation is made.
The driven background is the n=0 (along-field averaged) GW response.
"""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.sparse import eye
from scipy.sparse.linalg import spsolve
from compressive_sheet import response

def background(omega_global,Q,sheet,model,a_over_L=1e-4):
    sol=response(omega_global,Q,sheet)
    x=sheet["x"]/a_over_L
    xi=sol["xi_over_Lh"]/a_over_L
    interp=CubicSpline(np.r_[-x[:0:-1],x],np.r_[-xi[:0:-1],xi],bc_type="not-a-knot")
    z=model["x"];X=interp(z);Xp=interp(z,1);Xpp=interp(z,2)
    B=model["B"];Bp=model["Bp"];Bpp=-2*B*Bp
    p=model["p"];pp=model["pp"];ppp=np.zeros_like(B) if model.get("kind")=="force_free" else -Bp*Bp-B*Bpp
    R=-Xp;b=-Bp*X-B*Xp;bp=-Bpp*X-2*Bp*Xp-B*Xpp
    P=-pp*X-(5/3)*p*Xp
    Pp=-ppp*X-(1+5/3)*pp*Xp-(5/3)*p*Xpp
    omega=omega_global*a_over_L
    U=-1j*omega*X;Up=-1j*omega*Xp
    F0=((5/3)*p+B*B)*Xpp+(2-5/3)*B*Bp*Xp
    extra={}
    if "Z" in model:
        Z=model["Z"];Zp=model["Zp"];Zpp=Z*(2*B*B-1)
        extra={"bz":-Zp*X-Z*Xp,"bzp":-Zpp*X-2*Zp*Xp-Z*Xpp}
        F0=((5/3)*p+B*B+Z*Z)*Xpp
    return {**extra,"R":R,"b":b,"bp":bp,"P":P,"Pp":Pp,"U":U,"Up":Up,"F0":F0,
            "omega":omega,"current_over_h":sol["current_over_h"]}

def forcing(model,lam,q,bg):
    n=len(model["x"]);psi,u,v,p1=np.split(q,4)
    D1=model["D1"];D2=model["D2"];k=model["k"];S=model["S"]
    div=D1@u-k*v
    r0=-div/lam
    dpsi=bg["b"]*u-bg["U"]*(D1@psi)
    du=-bg["U"]*(D1@u)-bg["Up"]*u+bg["b"]*(D2@psi)+bg["bp"]*(D1@psi)
    du-=bg["R"]*(lam+2*model["drag"])*u+r0*bg["F0"]
    dv=-bg["U"]*(D1@v)+k*bg["bp"]*psi-bg["R"]*(lam+2*model["drag"])*v
    dp=-bg["U"]*(D1@p1)-u*bg["Pp"]-(5/3)*bg["P"]*div-(5/3)*p1*bg["Up"]
    if model["ohmic_heating"]: dp-=2*(2/3)/S*bg["bp"]*(D2@psi)
    return np.r_[dpsi,du,dv,dp]

def transfer(omega_global,Q,sheet,model,lam,q):
    bg=background(omega_global,Q,sheet,model)
    source=forcing(model,lam,q,bg)
    M=(lam-1j*bg["omega"])*eye(len(q),format="csc")-model["L"]
    r=spsolve(M,source)
    i=np.argmin(abs(model["x"]))
    return r[i],bg["current_over_h"]

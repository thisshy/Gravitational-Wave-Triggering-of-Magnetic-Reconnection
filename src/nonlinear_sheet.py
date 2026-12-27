"""Nonlinear continuation of the hot, density-structured force-free sheet.

State amplitudes (psi,ux,v,w,bz,p1,rho1): scalar fields use cosine and
uy=-v*sin, uz=-w*sin. The fixed y-endpoint parity is closed under nonlinear
evolution; z is invariant. An equilibrium electric/heat source maintains the
background. The perturbed compressible resistive MHD equations are evolved,
with scalar Spitzer eta, field-aligned conduction, and tabulated radiation.
No Hall terms. This is the existing supported-sheet model, not line-tied RMHD.
"""
import numpy as np
from scipy.sparse import bmat,diags,csc_matrix,eye
from scipy.sparse.linalg import splu
from transport_tearing import transport_mode
from thermal_seeding import MP
from radiative_loss import colgan_loss

class NonlinearSheet:
    def __init__(self,N=1201,harmonics=8,n_y=10):
        r,m,q,left=transport_mode(10000.,n_y,N=N,beta=.4,conduction=True,
            radiation=True,thermal_drag=True,photon_energy_eV=100.,return_fields=True)
        self.result=r;self.m=m;self.mode=q.real.reshape(7,-1)
        self.nx=len(m["x"]);self.harmonics=harmonics;self.ny=4*harmonics+4
        self.k=m["k"];self.x=m["x"];self.d1=m["D1"]
        self.dxx=m["D2"]+self.k**2*eye(self.nx,format="csc")
        self.B=m["B"];self.Bp=m["Bp"];self.Z=m["Z"];self.Zp=m["Zp"]
        self.rho=m["rho"];self.rhop=2*self.Z*self.Zp
        self.p=.2;self.gm=2/3;self.drag=m["drag"]
        self.eta=m["eta_relative"]/r["S_a"]
        self.ep=m["eta_p"];self.er=m["eta_rho"]
        self.lnL=r["lnLambda"]-1.5*np.log(self.rho)
        self.etap=self.eta*(1.5-1.5/self.lnL)*self.rhop/self.rho
        self.chi=self.gm*1e-11*(r["T_K"]/self.rho)**2.5*r["T_K"]/(r["rho_kg_m3"]*r["vA_m_s"]**3*r["a_m"])
        cooling,alpha=colgan_loss(r["T_K"]/self.rho)
        self.cooling=cooling;self.alpha=alpha
        self.rad=self.gm*(r["rho_kg_m3"]/MP*self.rho)**2*cooling*(r["a_m"]/r["vA_m_s"])/(r["rho_kg_m3"]*r["vA_m_s"]**2)
        self.phase=np.array([1,1,1j,1j,1,1,1])[:,None]
        self.wave=np.arange(self.ny//2+1)*self.k
        self.L=[self.operator(j*self.k) for j in range(harmonics+1)]
        self.operator_match=float(np.linalg.norm((self.L[1]-m["L"]).data)/max(np.linalg.norm(m["L"].data),1e-300))
        self.lam=r["lambda_a"];self.ta=r["a_m"]/r["vA_m_s"]
        self.delta=(2*self.lam*self.eta[self.nx//2]/self.k**2)**.25
        self.threshold=self.delta**2/4
    def operator(self,k):
        d=lambda v:diags(np.broadcast_to(v,self.x.shape),format="csc")
        z=csc_matrix((self.nx,self.nx));D=self.dxx-k*k*eye(self.nx,format="csc")
        X=self.d1;B=self.B;Bp=self.Bp;Z=self.Z;Zp=self.Zp
        inv=1/self.rho;eta=self.eta;ep=self.ep;er=self.er;gm=self.gm;p=self.p
        cs2=5/3*p;J2=Bp*Bp+Zp*Zp;I=eye(self.nx,format="csc")
        rows=[
          [d(eta)@D,d(B),z,z,z,-d(Bp*ep),-d(Bp*er)],
          [d(inv*B)@D+d(inv*Bp)@X,-2*self.drag*I,z,z,-d(inv*Z)@X-d(inv*Zp),-d(inv)@X,z],
          [d(inv*k*Bp),z,-2*self.drag*I,z,-d(inv*k*Z),-d(inv*k),z],
          [d(inv*k*Zp),z,z,-2*self.drag*I,d(inv*k*B),z,z],
          [z,-d(Zp)-d(Z)@X,d(k*Z),-d(k*B),d(eta)@D+d(self.etap)@X,X@d(Zp*ep),X@d(Zp*er)],
          [-2*gm*d(eta*Bp)@D+d(k*k*self.chi*B*self.rhop/self.rho**2),
            -cs2*X,cs2*k*I,z,2*gm*d(eta*Zp)@X,
            d(gm*J2*ep-k*k*self.chi*B*B/(p*self.rho)-self.rad*self.alpha/p),
            d(gm*J2*er+k*k*self.chi*B*B/self.rho**2-self.rad*(2-self.alpha)/self.rho)],
          [z,-d(self.rho)@X-d(self.rhop),d(k*self.rho),z,z,z,z]]
        return bmat(rows,format="csc")
    def dx(self,f):
        return (self.d1@f.reshape(-1,self.nx).T).T.reshape(f.shape)
    def dy(self,f):
        return np.fft.irfft(1j*self.wave[:,None]*np.fft.rfft(f,axis=0),n=self.ny,axis=0)
    def to_real(self,q):
        spec=np.zeros((self.ny//2+1,7,self.nx),complex)
        spec[:self.harmonics+1]=q*self.phase*self.ny/2
        spec[0]*=2
        return np.fft.irfft(spec,n=self.ny,axis=0)
    def from_real(self,f):
        q=np.fft.rfft(f,axis=0)[:self.harmonics+1]*2/self.ny/self.phase
        q[0]/=2
        return q.real
    def nonlinear(self,q):
        f=self.to_real(q)
        psi,u,v,w,z,p,r=[f[:,j,:] for j in range(7)]
        psi_x,u_x,v_x,w_x,z_x,p_x,r_x=[self.dx(f[:,j,:]) for j in range(7)]
        psi_y,u_y,v_y,w_y,z_y,p_y,r_y=[self.dy(f[:,j,:]) for j in range(7)]
        lap=(self.dxx@psi.T).T+self.dy(psi_y)
        div=u_x+v_y;rho=self.rho+r
        if np.min(rho)<=0 or np.min(self.p+p)<=0:
            raise FloatingPointError("Nonpositive fluid density or pressure")
        lp=np.log1p(p/self.p);lr=np.log1p(r/self.rho)
        deta=self.eta*np.expm1(1.5*(lr-lp)+np.log1p((lp-1.5*lr)/self.lnL))
        deta2=deta-self.ep*p-self.er*r
        eta=self.eta+deta
        linx=self.B*lap+self.Bp*psi_x-self.Z*z_x-self.Zp*z-p_x
        liny=self.Bp*psi_y-self.Z*z_y-p_y
        linz=self.B*z_y+self.Zp*psi_y
        n=np.empty_like(f)
        n[:,0,:]=-u*psi_x-v*psi_y+deta*lap-deta2*self.Bp
        n[:,1,:]=(-z*z_x-lap*psi_x)/rho-r/(self.rho*rho)*linx-u*u_x-v*u_y
        n[:,2,:]=(-lap*psi_y-z*z_y)/rho-r/(self.rho*rho)*liny-u*v_x-v*v_y
        n[:,3,:]=(-z_y*psi_x+z_x*psi_y)/rho-r/(self.rho*rho)*linz-u*w_x-v*w_y
        n[:,4,:]=-u*z_x-v*z_y-z*div+psi_y*w_x-psi_x*w_y
        n[:,4,:]+=self.dx(deta*z_x+deta2*self.Zp)+self.dy(deta*z_y)
        J0=self.Bp**2+self.Zp**2
        heat=self.gm*(deta2*J0+2*deta*(self.Zp*z_x-self.Bp*lap)+eta*(z_x*z_x+z_y*z_y+lap*lap))
        # Nonlinear anisotropic heat flux, subtracting its analytic linear part.
        dtemp=(p/self.p-r/self.rho)/rho
        temp=1/self.rho+dtemp
        tx=-self.rhop/self.rho**2+self.dx(dtemp);ty=self.dy(dtemp)
        by=self.B-psi_x;bz=self.Z+z;b2=psi_y**2+by**2+bz**2
        bdt=psi_y*tx+by*ty
        chi=self.chi*np.exp(2.5*(lp-lr))
        fx=chi*psi_y*bdt/b2;fy=chi*by*bdt/b2
        t1=p/(self.p*self.rho)-r/self.rho**2
        fylinear=self.chi*self.B*(self.B*self.dy(t1)-psi_y*self.rhop/self.rho**2)
        heat+=self.dx(fx)+self.dy(fy-fylinear)
        cool,_=colgan_loss(self.result["T_K"]*temp)
        change=2*lr+np.log(cool/self.cooling)
        heat-=self.rad*(np.expm1(change)-self.alpha*p/self.p-(2-self.alpha)*r/self.rho)
        n[:,5,:]=-u*p_x-v*p_y-5/3*p*div+heat
        n[:,6,:]=-u*r_x-v*r_y-r*div
        return self.from_real(n)
    def prepare_step(self,dt,ratio=1.):
        I=eye(7*self.nx,format="csc")
        self.lu=[splu((1+2*ratio)/(1+ratio)*I-dt*L) for L in self.L]
        self.dt=dt;self.step_ratio=ratio
    def step(self,q,old,n,oldn):
        r=self.step_ratio
        rhs=(1+r)*q-r*r/(1+r)*old+self.dt*((1+r)*n-r*oldn)
        return np.array([lu.solve(a.ravel()).reshape(7,self.nx) for lu,a in zip(self.lu,rhs)])
    def diagnostics(self,q):
        mid=self.nx//2
        real=self.to_real(q)[:,0,:]
        flux=real[:,mid]
        rec=float(flux.max()-flux.min())
        oy=int(np.argmax(flux));xp=self.x[mid:]
        equilibrium=-np.logaddexp(xp,-xp)+np.log(2.)
        level=equilibrium+real[oy,mid:]-flux.min()
        crossing=np.flatnonzero(level<=0)
        j=int(crossing[0]) if len(crossing) else len(xp)-1
        width=float(np.interp(0.,level[max(j-1,0):j+1][::-1],xp[max(j-1,0):j+1][::-1]))
        return dict(reconnected_flux=rec,separatrix_halfwidth_over_delta=width/self.delta,halfwidth_over_delta=float(np.sqrt(2*max(rec,0))/self.delta),
            fundamental_flux=float(q[1,0,mid]),highest_harmonic_ratio=float(abs(q[-1,0,mid])/max(abs(q[1,0,mid]),1e-300)))

"""Equivalent Fourier derivatives with a fast, still oversampled real grid.

The retained 128 modes, operators, time integration and physics are unchanged.
The real grid is at least the original 4*harmonics+4 points. Direct spectral
first/second derivatives avoid forward FFTs of already known coefficients.
"""
import numpy as np
from scipy.fft import next_fast_len
from nonlinear_sheet import NonlinearSheet
from radiative_loss import colgan_loss


class FastSheet(NonlinearSheet):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ny=next_fast_len(self.ny,real=True)
        self.wave=np.arange(self.ny//2+1)*self.k

    def nonlinear(self,q):
        # Exact derivatives of the represented Fourier polynomial require no forward FFT.
        spec=np.zeros((self.ny//2+1,7,self.nx),complex)
        spec[:self.harmonics+1]=q*self.phase*self.ny/2
        spec[0]*=2
        f=np.fft.irfft(spec,n=self.ny,axis=0)
        fy=np.fft.irfft(1j*self.wave[:,None,None]*spec,n=self.ny,axis=0)
        psi,u,v,w,z,p,r=[f[:,j,:] for j in range(7)]
        psi_x,u_x,v_x,w_x,z_x,p_x,r_x=[self.dx(f[:,j,:]) for j in range(7)]
        psi_y,u_y,v_y,w_y,z_y,p_y,r_y=[fy[:,j,:] for j in range(7)]
        lap=(self.dxx@psi.T).T+np.fft.irfft(-self.wave[:,None]**2*spec[:,0,:],n=self.ny,axis=0)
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
        fylinear=self.chi*self.B*(self.B*(p_y/(self.p*self.rho)-r_y/self.rho**2)-psi_y*self.rhop/self.rho**2)
        heat+=self.dx(fx)+self.dy(fy-fylinear)
        cool,_=colgan_loss(self.result["T_K"]*temp)
        change=2*lr+np.log(cool/self.cooling)
        heat-=self.rad*(np.expm1(change)-self.alpha*p/self.p-(2-self.alpha)*r/self.rho)
        n[:,5,:]=-u*p_x-v*p_y-5/3*p*div+heat
        n[:,6,:]=-u*r_x-v*r_y-r*div
        return self.from_real(n)

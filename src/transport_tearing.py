"""Density-structured force-free tearing with Spitzer transport response.

q=(psi,ux,v,w,bz,p1,rho1); uy=i*v, uz=i*w. Uniform background p,
rho=1+contrast*sech(x)^2. An external equilibrium source holds the profile.
Only its equilibrium part is imposed; perturbations evolve through the stated
resistive, adiabatic model. Optional radiation uses fixed volumetric equilibrium heating;\nits photon energy moment is an explicit noise parameter. Optional field-aligned Spitzer heat conduction
includes its equilibrium-direction perturbation and heat-flux noise.
"""
import numpy as np
from scipy.sparse import bmat,diags,csc_matrix
from scipy.sparse.linalg import eigs
from forcefree_tearing import make_forcefree
from tearing_modes import growing_mode
from thermal_seeding import thermodynamics,MU0,KB,MP,QE
from radiative_loss import colgan_loss

def transport_mode(a,n_y,contrast=1.,transport="spitzer",N=4801,H=1e8,Lz=1e8,
                   Q=1000,L=1e8,hall=False,return_fields=False,conduction=False,thermal_drag=False,electron_pressure=False,beta=.02,radiation=False,photon_energy_eV=0.,
                   shift_factor=1., velocity_antinode=False):
    phys=thermodynamics(beta=beta);beta=phys["beta"];vA=phys["vA_m_s"]
    eta0=phys["eta_perp_m2_s"];S=a*vA/eta0;ta=a/vA;k=n_y*np.pi*a/H
    drag=np.pi*np.sqrt(1+5/3*beta/2)/(2*Q)*a/L
    m=make_forcefree(k,S,N=N,beta=beta,drag=drag,xmax=20/k)
    x=m["x"];D1=m["D1"];D2=m["D2"];B=m["B"];Bp=m["Bp"];Z=m["Z"];Zp=m["Zp"]
    rho=1+contrast*Z*Z;rhop=2*contrast*Z*Zp;inv=1/rho
    p=beta/2;cs2=5/3*p;lnL=phys["lnLambda"]-1.5*np.log(rho)
    erel=np.ones_like(x) if transport=="constant" else rho**1.5*lnL/phys["lnLambda"]
    eta=erel/S
    etap=np.zeros_like(x) if transport=="constant" else eta*(1.5-1.5/lnL)*rhop/rho
    ep=eta*(-1.5+1/lnL)/p if transport=="spitzer" else np.zeros_like(x)
    er=eta*(1.5-1.5/lnL)/rho if transport=="spitzer" else np.zeros_like(x)
    d=lambda v:diags(np.broadcast_to(v,x.shape),format="csc")
    zero=csc_matrix(D1.shape);I=d(1);J2=Bp*Bp+Zp*Zp;gm=2/3
    kappa=1e-11*(phys["T_K"]/rho)**2.5 if conduction else np.zeros_like(x)
    chi=gm*kappa*phys["T_K"]/(phys["rho_kg_m3"]*vA*vA*a*vA)
    chi_inf=gm*1e-11*phys["T_K"]**3.5/(phys["rho_kg_m3"]*vA*vA*a*vA) if conduction else 0.
    blocks=[
    [d(eta)@D2,d(B),zero,zero,zero,-d(Bp*ep),-d(Bp*er)],
    [d(inv*B)@D2+d(inv*Bp)@D1,-2*drag*I,zero,zero,-d(inv*Z)@D1-d(inv*Zp),-d(inv)@D1,zero],
    [d(inv*k*Bp),zero,-2*drag*I,zero,-d(inv*k*Z),-d(inv*k),zero],
    [d(inv*k*Zp),zero,zero,-2*drag*I,d(inv*k*B),zero,zero],
    [zero,-d(Zp)-d(Z)@D1,d(k*Z),-d(k*B),d(eta)@D2+d(etap)@D1,D1@d(Zp*ep),D1@d(Zp*er)],
    [-2*gm*d(eta*Bp)@D2,-cs2*D1,cs2*k*I,zero,2*gm*d(eta*Zp)@D1,gm*d(J2*ep),gm*d(J2*er)],
    [zero,-d(rho)@D1-d(rhop),d(k*rho),zero,zero,zero,zero]]
    if conduction:
        blocks[5][0]=blocks[5][0]+d(k*k*chi*B*rhop/rho**2)
        blocks[5][5]=blocks[5][5]-d(k*k*chi*B*B/(p*rho))
        blocks[5][6]=blocks[5][6]+d(k*k*chi*B*B/rho**2)
    electron_p_source=np.zeros(7*len(x),dtype=complex)
    electron_r_source=np.zeros(7*len(x),dtype=complex)
    if hall:
        dd=phys["ion_skin_depth_m"]/a;ivp=-rhop/rho**2;Bpp=-2*B*Bp
        blocks[0][0]=blocks[0][0]-1j*dd*k*d(inv*Zp)
        blocks[0][4]=-1j*dd*k*d(inv*B)
        blocks[4][0]=1j*dd*k*(d(inv*B)@D2-d(inv*Bpp+ivp*Bp))
        blocks[4][4]=blocks[4][4]+1j*dd*k*d(ivp*Z)
        if electron_pressure:
            # Common electron/ion temperature: pe=p/2. Biermann induction and
            # the electron enthalpy carried by u_e=u-J/(e n) are both retained.
            blocks[4][5]=blocks[4][5]+.5j*dd*k*d(ivp)
            blocks[5][4]=blocks[5][4]+1j*dd*k*(5/3*p/2)*d(ivp)
            blocks[5][5]=blocks[5][5]-.5j*dd*k*d(inv*Zp)
            blocks[5][6]=blocks[5][6]+1j*dd*k*(5/3*p/2)*d(Zp/rho**2)
            nx=len(x)
            electron_p_source[4*nx:5*nx]=.5j*dd*k*ivp
            electron_p_source[5*nx:6*nx]=-.5j*dd*k*inv*Zp
            electron_r_source[5*nx:6*nx]=1j*dd*k*(5/3*p/2)*Zp/rho**2
    m["L"]=bmat(blocks,format="csc")
    lam,q,meta=growing_mode(m, shift_factor=shift_factor)
    # The seven-field operator is more nonnormal; refine once near the located root.
    if meta["absolute_residual"]>1e-4*abs(lam):
        vals,qq=eigs(m["L"],k=1,sigma=.999*lam,tol=1e-10,v0=q if hall else q.real,maxiter=400)
        lam=vals[0];q=qq[:,0];q/=q[np.argmin(abs(x))]
        meta["refined_absolute_residual"]=float(np.linalg.norm(m["L"]@q-lam*q)/np.linalg.norm(q))
        meta["refined_lambda"]=[float(lam.real),float(lam.imag)]
    rad_p=np.zeros_like(x);rad_r=np.zeros_like(x);loss=np.zeros_like(x)
    rad_pi=0.;rad_ri=0.;mode_overlap=1.
    if radiation:
        cooling,alpha=colgan_loss(phys["T_K"]/rho)
        loss=(phys["rho_kg_m3"]/MP*rho)**2*cooling
        rate=gm*loss*ta/(phys["rho_kg_m3"]*vA*vA)
        rad_p=-rate*alpha/p;rad_r=-rate*(2-alpha)/rho
        ci,loss_slope=colgan_loss(phys["T_K"])
        ratei=gm*(phys["rho_kg_m3"]/MP)**2*float(ci)*ta/(phys["rho_kg_m3"]*vA*vA)
        rad_pi=-ratei*float(loss_slope)/p;rad_ri=-ratei*(2-float(loss_slope))
        rb=[[zero for j in range(7)] for i in range(7)]
        rb[5][5]=d(rad_p);rb[5][6]=d(rad_r)
        m["L"]=m["L"]+bmat(rb,format="csc")
        base_q=q.copy();meta["uncooled_lambda"]=[float(lam.real),float(lam.imag)]
        vals,qq=eigs(m["L"],k=1,sigma=lam,tol=1e-10,v0=q.real,maxiter=500)
        lam=vals[0];q=qq[:,0];q/=q[np.argmin(abs(x))]
        mode_overlap=float(abs(base_q.conj()@q)/(np.linalg.norm(base_q)*np.linalg.norm(q)))
        meta["radiative_relative_residual"]=float(np.linalg.norm(m["L"]@q-lam*q)/np.linalg.norm(q)/abs(lam))
        meta["radiative_mode_overlap"]=mode_overlap
    _,vec=eigs(m["L"].T,k=1,sigma=.999*lam if radiation else .97*lam,tol=2e-8,maxiter=400)
    left=vec[:,0];left/=left@q
    lp,lu,lv,lw,lz,lh,lr=np.split(left,7)
    # Projection of y/(2a) on sin(k y/a), normalized on [-H,H].
    # Half-integer cosines for the flux impose a velocity antinode at each end.
    if velocity_antinode:
        if not float(n_y-.5).is_integer():
            raise ValueError("Velocity antinodes require half-integer n_y")
        sv=(-1)**int(n_y)/(k*np.pi*n_y)
    else:
        sv=(-1)**(int(n_y)+1)/k if float(n_y).is_integer() else 0.
    outer=np.array([[-2*drag,-k,0.],[cs2*k,-chi_inf*k*k/p,chi_inf*k*k],[k,0.,0.]])
    outer[1,1]+=rad_pi;outer[1,2]+=rad_ri
    vv,pp,rr=np.linalg.solve(lam*np.eye(3)-outer,np.array([sv,0.,0.]))
    cond_p=k*k*(chi_inf/p-chi*B*B/(p*rho))
    cond_r=k*k*(chi*B*B/rho**2-chi_inf)
    deta=ep*pp+er*rr
    Cmag=(lz@(k*Z))*vv
    Crho=(lv@(k*(1-inv)))*pp+(lr@(k*(rho-1)))*vv
    Ceta=lp@(-Bp*deta)+lz@(D1@(Zp*deta))+lh@(gm*J2*deta)
    Ccond=lh@(cond_p*pp+cond_r*rr)
    Celectron=left@(electron_p_source*pp+electron_r_source*rr)
    Crad=lh@((rad_p-rad_pi)*pp+(rad_r-rad_ri)*rr)
    C=Cmag+Crho+Ceta+Ccond+Celectron+Crad
    gx=k*lz;gy=-D1.T@lz-gm*Zp*lh;gz=-lp+gm*Bp*lh
    norm=float(np.sum(erel*(abs(gx)**2+abs(gy)**2+abs(gz)**2)/(rho*np.gradient(x))))
    theta=2*MU0*KB*phys["T_K"]/(phys["B_T"]**2*a*2*H*Lz)
    D_ohm=theta/S*norm
    D_heat=float(theta*np.sum(gm*chi*abs(k*B*lh)**2/(rho*rho*np.gradient(x))))
    D_drag=float(2*drag*theta*np.sum((abs(lu)**2+abs(lv)**2+abs(lw)**2)/(rho*rho*np.gradient(x)))) if thermal_drag else 0.
    # Poisson radiation noise: <delta Q delta Q>=Q E_eff delta(V) delta(t).
    # Real cosine projection supplies 2/V; D is half the projected covariance.
    D_rad_per_eV=float(gm**2*ta*QE/((phys["rho_kg_m3"]*vA*vA)**2*a*2*H*Lz)*
                       np.sum(loss*abs(lh)**2/np.gradient(x)))
    D_rad=photon_energy_eV*D_rad_per_eV
    D=D_ohm+D_heat+D_drag+D_rad;sig=np.sqrt(D/lam.real)
    bound=abs(C)*abs(lam)**2/lam.real
    naive=sv*np.sum(lv)
    def cc(v): return [float(v.real),float(v.imag)]
    result=dict(a_m=a,n_y=n_y,N=N,ka=k,S_a=S,**phys,
        center_to_outer_density=1+contrast,radiation=radiation,photon_energy_eV=photon_energy_eV,radiative_mode_overlap=mode_overlap,transport=transport,hall=hall,conduction=conduction,thermal_drag=thermal_drag,electron_pressure=electron_pressure,
        eta_center_m2_s=float(eta0*erel[len(x)//2]),
        lambda_a=float(lam.real),lambda_imag=float(lam.imag),gamma_per_s=float(lam.real/ta),
        C=cc(C),C_magnetic=cc(Cmag),C_density=cc(Crho),C_resistivity=cc(Ceta),C_conduction=cc(Ccond),C_electron_pressure=cc(Celectron),C_radiation=cc(Crad),
        projection_identity_relative_difference=float(abs(C-naive)/max(abs(C),1e-300)),
        noise_norm=norm,theta=theta,diffusion_D=D,diffusion_ohmic=D_ohm,diffusion_heat=D_heat,diffusion_drag=D_drag,diffusion_radiative=D_rad,diffusion_radiative_per_eV=D_rad_per_eV,effective_seed_std=float(sig),
        GW_to_thermal_bound_at_h1e17=float(bound*1e-17/sig),
        h_for_seed_ratio_one=(float(sig/bound) if bound>0 else float("inf")),eigenmode=meta)

    if return_fields:
        m.update(rho=rho,eta_p=ep,eta_rho=er,eta_relative=erel,outer_matrix=outer,conduction_pressure=cond_p,conduction_density=cond_r,radiation_pressure=rad_p-rad_pi,radiation_density=rad_r-rad_ri)
        return result,m,q,left
    return result

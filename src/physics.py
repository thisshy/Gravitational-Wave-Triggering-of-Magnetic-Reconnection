"""Finite GW forcing and conditional triggering bounds; all quantities in SI.

No fitted solar reconnection threshold is assumed. The probability bounds require
a specified Gaussian forcing covariance in the GW-driven degree(s) of freedom.
"""
import numpy as np
from scipy.integrate import solve_ivp, simpson
from scipy.special import erf, erfinv, ndtr, ndtri

G = 6.67430e-11
C = 299792458.0
MSUN = 1.988409870698051e30
PC = 3.085677581491367e16

def packet(t, f_hz, tau_s):
    """s and exact second derivative for exp[-t²/(2 tau²)] cos(2 pi f t)."""
    w = 2 * np.pi * f_hz
    t = np.asarray(t)
    e = np.exp(-0.5 * (t / tau_s)**2)
    s = e * np.cos(w * t)
    dd = e * ((t*t/tau_s**4 - 1/tau_s**2 - w*w) * np.cos(w*t)
              + 2*t*w/tau_s**2 * np.sin(w*t))
    return s, dd

def packet_curvature_energy(f_hz, tau_s):
    """Exact integral of s''(t)^2 over the real line.

    Gaussian integrals, including the counterrotating contribution.
    """
    w = 2*np.pi*f_hz
    return np.sqrt(np.pi)/(8*tau_s**3) * (
        4*(w*tau_s)**4 + 12*(w*tau_s)**2 + 3
        + 3*np.exp(-(w*tau_s)**2))

def total_variation_bound(rho):
    return erf(np.asarray(rho)/(2*np.sqrt(2)))

def rho_for_delta(delta):
    return 2*np.sqrt(2)*erfinv(delta)

def event_roc_upper(p0, rho):
    return ndtr(ndtri(p0) + rho)

def acceleration_diffusion(f0_hz, Q, v_rms_m_s):
    """Closure D_a=2 gamma <v²>; requires stationary white acceleration driving."""
    gamma = 2*np.pi*f0_hz/(2*Q)
    return 2*gamma*v_rms_m_s**2

def packet_rho(h, f_hz, tau_s, ell_m, D_a):
    # dv = b dt + (ell/2) h s'' dt + sqrt(2 D_a) dW.
    return abs(h*ell_m)*np.sqrt(packet_curvature_energy(f_hz,tau_s)/(8*D_a))

def acceleration_psd_for_delta(h, f_hz, tau_s, ell_m, delta):
    """Largest white one-sided input acceleration PSD compatible with target delta.
    Necessary condition only. S_a=4D_a; rho²=2 integral(a_g²)/S_a.
    """
    return (h*ell_m)**2*packet_curvature_energy(f_hz,tau_s)/(2*rho_for_delta(delta)**2)

def normalized_response(Q, cycles_per_tau, frequency_ratio=1.0):
    """Use u=omega0*t, z=xi/(ell*h); z''+z'/Q+z=s''/2."""
    sigma = 2*np.pi*cycles_per_tau/frequency_ratio
    start, stop = -6*sigma, 6*sigma+8*Q
    step = 2*np.pi/48/max(1,frequency_ratio)
    u = np.linspace(start,stop,int(np.ceil((stop-start)/step))+1)
    def source(x):
        e = np.exp(-0.5*(x/sigma)**2)
        r=frequency_ratio
        return e*((x*x/sigma**4-1/sigma**2-r*r)*np.cos(r*x)
                  +2*x*r/sigma**2*np.sin(r*x))
    def rhs(x,y):
        return (y[1], -y[1]/Q-y[0]+0.5*source(x))
    sol = solve_ivp(rhs,(start,stop),(0.,0.),t_eval=u,
                    method="DOP853",rtol=2e-9,atol=2e-11,max_step=0.5)
    if not sol.success:
        raise RuntimeError(sol.message)
    return u,sol.y[0],sol.y[1]

def binary_amplitude(f_hz,m1_msun,m2_msun,distance_mpc):
    """Leading quadrupole, face-on peak h_+; detector-frame masses, luminosity d.
    Low-frequency inspiral only, f<=0.3 f_ISCO in main calculation.
    """
    m1,m2=m1_msun*MSUN,m2_msun*MSUN
    mc=(m1*m2)**0.6/(m1+m2)**0.2
    return 4*(G*mc)**(5/3)*(np.pi*np.asarray(f_hz))**(2/3)/(C**4*distance_mpc*1e6*PC)

def binary_fdot(f_hz,m1_msun,m2_msun):
    m1,m2=m1_msun*MSUN,m2_msun*MSUN
    mc=(m1*m2)**0.6/(m1+m2)**0.2
    return (96/5)*np.pi**(8/3)*(G*mc/C**3)**(5/3)*np.asarray(f_hz)**(11/3)

def f_isco(m1_msun,m2_msun):
    return C**3/(6**1.5*np.pi*G*(m1_msun+m2_msun)*MSUN)

def chirp_rho_squared(fmin,fmax,m1_msun,m2_msun,distance_mpc,ell_m,D_a,window_s):
    """Adiabatic, cycle-averaged curvature exposure; finite pre-fmax lifetime.
    rho² = integral[(ell*h*omega²/2)²/(4D_a)] df/fdot.
    Ends at fmax, and starts at most window_s earlier.
    """
    k=binary_fdot(1.,m1_msun,m2_msun)
    fstart=max(fmin,(fmax**(-8/3)+(8/3)*k*window_s)**(-3/8))
    f=np.geomspace(fstart,fmax,4097)
    h=binary_amplitude(f,m1_msun,m2_msun,distance_mpc)
    ag=0.5*ell_m*h*(2*np.pi*f)**2
    integrand=ag**2/(4*D_a*binary_fdot(f,m1_msun,m2_msun))
    return float(simpson(integrand,x=f)),float(fstart)

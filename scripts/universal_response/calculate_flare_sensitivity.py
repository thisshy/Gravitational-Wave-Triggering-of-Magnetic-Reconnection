"""Causal first-order response of the final B1 clock to local magnetic flux."""
import numpy as np
from scipy.integrate import solve_ivp
from common import ROOT, OUT, write_json
from flare_model import parameters, integrate


def sensitivity(curve,p,branch=0):
    time=curve['time_s'];x=curve['displacement'][branch];v=curve['velocity'][branch]
    flux=curve['xray_flux_W_m2'][branch]
    event=curve['branch_statistics'][branch]['B1_time_s']
    if event is None or event-time[0]<=60:
        raise ValueError('A full-window B1 crossing is required')
    k=np.searchsorted(time,event)-1
    slope=(flux[k+1]-flux[k])/(time[k+1]-time[k])
    prefactor=p['energy_scale_J']*p['goes_band_fraction_of_dissipation']/(p['xray_cooling_time_s']*p['observer_area_m2'])
    c=prefactor/(60*slope)
    tau,zeta,cooling=p['alfven_time_s'],p['damping'],p['xray_cooling_time_s']
    def adjoint(t,lam):
        xx=np.interp(t,time,x);vv=np.interp(t,time,v)
        return [-(1-3*xx**2)*lam[1]/tau,
                -(lam[0]-zeta*lam[1]+2*zeta*vv*lam[2])/tau,
                lam[2]/cooling-lam[3],0.]
    recent=solve_ivp(adjoint,(event,event-60),[0,0,0,c],dense_output=True,
                     max_step=1,rtol=1e-9,atol=1e-11)
    start=recent.y[:,-1].copy();start[3]-=c
    early=solve_ivp(adjoint,(event-60,time[0]),start,dense_output=True,
                    max_step=5,rtol=1e-9,atol=1e-11)
    if not recent.success or not early.success:
        raise RuntimeError('B1 adjoint did not finish')
    grid=np.r_[np.arange(time[0],event,1.),event]
    last=grid>=event-60
    lam=np.empty((4,len(grid)))
    lam[:,last]=recent.sol(grid[last]);lam[:,~last]=early.sol(grid[~last])
    kernel=lam[1]/(tau*p['trigger_flux_scale_Wb'])
    return grid,kernel


def main():
    p=parameters()
    original=np.load(ROOT/'results/coupled_flare_positive_case/lightcurves.npz')
    ts=original['local_time_s'];phi=original['local_flux_control_Wb']
    curve=integrate(ts,phi,p)
    grid,kernel=sensitivity(curve,p)
    integral=float(np.trapezoid(kernel,grid))
    shifted=integrate(ts,phi+.01,p)
    finite=(curve['branch_statistics'][0]['B1_time_s']-shifted['branch_statistics'][0]['B1_time_s'])/.01
    error=abs(finite-integral)/abs(finite)
    difference=np.interp(grid,ts,original['local_flux_GW_Wb']-phi)
    predicted=float(np.trapezoid(kernel*difference,grid))
    actual=integrate(ts,np.stack((phi,original['local_flux_GW_Wb'])),p)['branch_statistics']
    report=dict(event='Trailing 60-s B1 crossing',constant_flux_sensitivity_s_per_Wb=integral,
                small_uniform_flux_finite_difference_s_per_Wb=float(finite),relative_check_difference=float(error),
                reference_B1_time_s=curve['branch_statistics'][0]['B1_time_s'],
                kernel_weighted_time_before_B1_s=float(curve['branch_statistics'][0]['B1_time_s']-np.trapezoid(grid*kernel,grid)/integral),
                first_order_prediction_for_existing_finite_GW_flux_change_s=predicted,
                actual_reference_B1_advance_s=actual[0]['B1_time_s']-actual[1]['B1_time_s'],
                interpretation='First-order kernel about the control trajectory. Full nonlinear B1 times remain the result at finite perturbation.')
    if error>.01:
        raise RuntimeError(f'B1 response check failed: {error}')
    dest=OUT/'flare_distance'
    np.savez_compressed(dest/'B1_flux_response.npz',time_s=grid,kernel_per_Wb=kernel)
    write_json(dest/'B1_flux_response_summary.json',report)
    print(__import__('json').dumps(report,indent=2),flush=True)


if __name__=='__main__':
    main()

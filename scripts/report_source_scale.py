"""Physical strain scale of the already selected IMR waveform."""
from pathlib import Path
import json,numpy as np
ROOT=Path(__file__).resolve().parents[1]
import lal,lalsimulation as ls
Mref=1e6;M=1e9;phase=.3055870564711318
ms=Mref*lal.MTSUN_SI;dt=ms/32;fmin=.002/ms
hp,hc=ls.SimInspiralChooseTDWaveform(Mref/2*lal.MSUN_SI,Mref/2*lal.MSUN_SI,
    0,0,0,0,0,0,100e6*lal.PC_SI,0,0,0,0,0,dt,fmin,fmin,lal.CreateDict(),ls.IMRPhenomT)
h=(hp.data.data-1j*hc.data.data)*(M/Mref);dt*=M/Mref
component=np.real(h*np.exp(1j*phase))
u=(component[:-4]-8*component[1:-3]+8*component[3:-1]-component[4:])/(12*dt)
acc=(u[:-4]-8*u[1:-3]+8*u[3:-1]-u[4:])/(12*dt)
# Store the strain rate at the generation mass. It is invariant under the
# mass/time rescaling at fixed distance used by run_smooth_formation.py.
(ROOT/"results").mkdir(exist_ok=True)
raw=hp.data.data-1j*hc.data.data
step=ms/32
rate=(raw[:-4]-8*raw[1:-3]+8*raw[3:-1]-raw[4:])/(12*step)
np.savez_compressed(ROOT/"results/oscillatory_rate_reference.npz",
    time_s=(np.arange(len(rate))+2-np.argmax(abs(raw)))*step,
    strain_rate=rate,reference_detector_mass_Msun=Mref,distance_Mpc=100)
out=dict(detector_total_mass_Msun=M,distance_Mpc=100.,polarization_phase_rad=phase,
    peak_complex_strain=float(np.max(abs(h))),peak_selected_strain=float(np.max(abs(component))),
    peak_selected_strain_rate_per_s=float(np.max(abs(u))),
    peak_selected_strain_acceleration_per_s2=float(np.max(abs(acc))),
    peak_tidal_acceleration_at_H_m_s2=float(.5*1e8*np.max(abs(acc))),
    interpretation="Amplitude scale of the fixed source, not a universal triggering threshold.")
(ROOT/"results/selected_source_scale.json").write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))

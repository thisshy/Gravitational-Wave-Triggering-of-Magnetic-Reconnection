"""SXR onset recovery on fixed contiguous GOES-16 observation blocks.

Uses unaltered science-quality minute samples including instrumental noise.
The 42.2-s shifted template is a timing benchmark, never a new MHD prediction.
"""
from pathlib import Path
import csv
import datetime as dt
import hashlib
import json
import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/observability_20261017'
OUT = ROOT / 'results/observability_20261017'
THRESHOLD = 1e-7
BASELINE_MINUTES = 30
BLOCK_MINUTES = 360
BASE_URL = ('https://data.ngdc.noaa.gov/platforms/solar-space-observing-satellites/'
            'goes/goes16/l2/data/xrsf-l2-avg1m_science/')

def jsonable(v):
    if isinstance(v, bytes): return v.decode('utf-8')
    if isinstance(v, np.ndarray): return v.tolist()
    if isinstance(v, np.generic): return v.item()
    return v

def attrs_of(var):
    return {k: jsonable(v) for k, v in var.attrs.items()
            if k not in ['DIMENSION_LIST', 'REFERENCE_LIST']}

def flag_condition(data, attrs, meaning):
    """Apply CF mask/value pairs, including compound masks and zero good flags."""
    names = attrs['flag_meanings'].split()
    if meaning not in names:
        raise ValueError(f'Unknown flag {meaning}; metadata has {names}')
    i = names.index(meaning)
    return (data.astype(np.int64) & int(attrs['flag_masks'][i])) == int(attrs['flag_values'][i])

def first_crossing(time, flux, threshold=THRESHOLD):
    indices = np.flatnonzero(np.asarray(flux) >= threshold)
    if not len(indices): return np.nan
    j = int(indices[0])
    if j == 0: return float(time[0])
    return float(time[j-1] + (threshold-flux[j-1]) * (time[j]-time[j-1]) / (flux[j]-flux[j-1]))

def describe(x):
    x = np.asarray(x, dtype=float)
    finite = x[np.isfinite(x)]
    if not len(finite): return dict(n=int(len(x)), n_finite=0, n_missing=int(len(x)))
    q = np.quantile(finite, [.025, .16, .5, .84, .975])
    return dict(n=int(len(x)), n_finite=int(len(finite)), n_missing=int(len(x)-len(finite)),
                mean_s=float(finite.mean()), std_s=float(finite.std(ddof=1)) if len(finite)>1 else 0.,
                rms_s=float(np.sqrt(np.mean(finite**2))), q025_s=float(q[0]), q16_s=float(q[1]),
                median_s=float(q[2]), q84_s=float(q[3]), q975_s=float(q[4]))

def independent_distribution(control, wave):
    """Exact empirical independent draws excluding same-block combinations."""
    control, wave = np.asarray(control, float), np.asarray(wave, float)
    valid = np.isfinite(control)[:, None] & np.isfinite(wave)[None, :]
    valid &= ~np.eye(len(control), len(wave), dtype=bool)
    difference = (control[:, None] - wave[None, :])[valid]
    result = describe(difference)
    total = len(control) * len(wave) - min(len(control), len(wave))
    result.update(n=int(total), n_missing=int(total-len(difference)),
                  finite_fraction=float(len(difference)/total) if total else None)
    if len(difference):
        result.update(prob_advance_gt_0=float(np.mean(difference>0)),
                      prob_advance_gt_60s=float(np.mean(difference>60)),
                      prob_delay=float(np.mean(difference<0)))
    return result

def load_blocks(year):
    path = DATA / f'sci_xrsf-l2-avg1m_g16_y{year}_v2-2-2.nc'
    with h5py.File(path) as f:
        metadata = {k: attrs_of(f[k]) for k in ['time','xrsb_flux','xrsb_flag',
                    'xrsb_num','xrsb_flag_excluded','electron_correction_flag']}
        variables = {k: f[k][:] for k in metadata}
        global_metadata = {k: jsonable(f.attrs[k]) for k in ['title','summary','date_created','time_coverage_start','time_coverage_end'] if k in f.attrs}
    t, flux = np.asarray(variables['time'], float), np.asarray(variables['xrsb_flux'], float)
    if np.any(np.diff(t) != 60): raise ValueError('Need full regular minute grid')
    start = dt.datetime(2000,1,1,12,tzinfo=dt.timezone.utc)+dt.timedelta(seconds=float(t[0]))
    if start != dt.datetime(year,1,1,tzinfo=dt.timezone.utc) or len(t)%BLOCK_MINUTES:
        raise ValueError('Blocks must align to UTC 00, 06, 12 and 18')
    q,e = variables['xrsb_flag'],variables['electron_correction_flag']
    qa,ea,fa = metadata['xrsb_flag'],metadata['electron_correction_flag'],metadata['xrsb_flux']
    finite = np.isfinite(flux) & (flux>=float(np.ravel(fa['valid_min'])[0])) & (flux<=float(np.ravel(fa['valid_max'])[0]))
    quality = flag_condition(q,qa,'good_data') & ~flag_condition(q,qa,'interpolated')
    full_count = (variables['xrsb_num'] >= 59) & (variables['xrsb_num'] <= 60)
    correction = flag_condition(e,ea,'e_correction_valid')
    for bad in ['e_correction_interp','e_correction_decay','xrsb_significant']:
        correction &= ~flag_condition(e,ea,bad)
    good = finite & quality & full_count & correction
    fb,gb = flux.reshape(-1,BLOCK_MINUTES),good.reshape(-1,BLOCK_MINUTES)
    usable = np.all(gb,axis=1)
    indices = np.flatnonzero(usable)
    rows=[]
    for j in range(len(fb)):
        available=fb[j][gb[j]]
        rows.append(dict(year=year,block_index=j,utc_start=(start+dt.timedelta(minutes=360*j)).isoformat(),
                         usable=int(usable[j]),valid_minutes=int(gb[j].sum()),
                         observed_valid_minutes_above_B1=int(np.sum(available>=THRESHOLD)),
                         median_W_m2=float(np.median(available)) if len(available) else np.nan))
    blocks=fb[usable]
    baseline=np.median(blocks[:,:BASELINE_MINUTES],axis=1)
    statistics=dict(year=year,file=str(path.relative_to(ROOT)),url=BASE_URL+path.name,
                    bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    total_minutes=int(len(t)),quality_valid_minutes=int(good.sum()),quality_valid_fraction=float(good.mean()),
                    excluded_minute_reason_counts_nonexclusive={'nonfinite_or_outside_valid_range':int((~finite).sum()),'bad_or_interpolated':int((~quality).sum()),'fewer_than_59_usable_seconds':int((~full_count).sum()),'electron_correction_unreliable_or_significant':int((~correction).sum())},
                    total_fixed_6h_blocks=int(len(usable)),usable_complete_6h_blocks=int(usable.sum()),
                    usable_complete_6h_fraction=float(usable.mean()),
                    valid_minute_fraction_at_or_above_B1=float(np.mean(flux[good]>=THRESHOLD)),
                    usable_minute_fraction_at_or_above_B1=float(np.mean(blocks>=THRESHOLD)) if len(blocks) else None,
                    usable_pre_event_baseline_fraction_at_or_above_B1=float(np.mean(baseline>=THRESHOLD)) if len(blocks) else None,
                    usable_first_minute_fraction_at_or_above_B1=float(np.mean(blocks[:,0]>=THRESHOLD)) if len(blocks) else None,
                    usable_entire_block_below_B1_count=int(np.sum(np.max(blocks,axis=1)<THRESHOLD)) if len(blocks) else 0,
                    metadata=metadata,global_metadata=global_metadata)
    np.savez_compressed(OUT/f'goes_background_blocks_{year}.npz',flux_W_m2=blocks,
                        block_index=indices,baseline_W_m2=baseline,minute_endpoint_s=60.*(np.arange(BLOCK_MINUTES)+1))
    return blocks,baseline,indices,rows,statistics

def run():
    OUT.mkdir(parents=True,exist_ok=True)
    source_path=ROOT/'results/coupled_flare_positive_case/lightcurves.npz'
    with np.load(source_path) as f:
        st=f['time_s'].copy();sc=f['flux_control_W_m2'].copy();sw=f['flux_GW_W_m2'].copy()
    # GOES timestamps label interval starts. Use endpoints to match model trailing means.
    time=60.*np.arange(1,int(st[-1]//60)+1)
    control=np.interp(time,st,sc);wave=np.interp(time,st,sw)
    benchmark=np.interp(time+42.2,st,sc)
    clean={'control':first_crossing(st,sc),'GW':first_crossing(st,sw),
           'benchmark_42p2s':first_crossing(st,sc)-42.2}
    sampled={'control':first_crossing(time,control),'GW':first_crossing(time,wave),
             'benchmark_42p2s':first_crossing(time,benchmark)}
    summary=dict(created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),model_source=str(source_path.relative_to(ROOT)),
                 model_source_sha256=hashlib.sha256(source_path.read_bytes()).hexdigest(),B1_W_m2=THRESHOLD,
                 source_flux_already_trailing_60s_mean=True,sampling_s=60.,
                 threshold_crossing_estimator='Linear interpolation between consecutive minute endpoints',
                 model_time_s=clean,sampled_model_time_s=sampled,positive_case_advance_s=clean['control']-clean['GW'],
                 benchmark_definition='Control light curve shifted earlier by 42.2 s. Timing benchmark only, not phase-averaged MHD.',
                 real_background_includes_instrument_noise=True,
                 distribution_interpretation='q025 to q975 are empirical recovery distribution quantiles, not confidence limits on the mean. Product combinations are not additional independent observations.',
                 left_censoring='If the first observed minute is already above the threshold, the onset is undefined in this block and represented by NaN, not t=60s.',
                 baseline_definition='Median of first 30 one-minute GOES observations in each fixed 6-h block',
                 block_selection='All fixed UTC 00/06/12/18 6-hour blocks, all 360 points good/noninterpolated/count>=59 of60/reliable electron correction without significant B-channel contamination, parsed from file metadata.',
                 estimators={'absolute_B1':'First crossing of F_model + B_GOES >= 1e-7 W/m2',
                             'baseline_subtracted_B1_increment':'First crossing of F_model + B_GOES - median(B_GOES first30min) >= 1e-7 W/m2. Different observational estimand.'},years={})
    all_block_rows=[];all_measurements=[]
    for year in [2020,2024]:
        blocks,baseline,indices,rows,stat=load_blocks(year)
        if not len(blocks): raise RuntimeError(f'No usable blocks in {year}')
        all_block_rows.extend(rows);stat['timing']={}
        measured={'year':np.full(len(blocks),year),'block_index':indices,'baseline_W_m2':baseline}
        backgrounds=blocks[:,:len(time)]
        for estimator in ['absolute_B1','baseline_subtracted_B1_increment']:
            bg=backgrounds if estimator=='absolute_B1' else backgrounds-baseline[:,None]
            times={};errors={};left_counts={};never_counts={}
            for branch,template in [('control',control),('GW',wave),('benchmark_42p2s',benchmark)]:
                recovered=np.array([first_crossing(time,row+template) for row in bg])
                left_censored=(bg[:,0]+template[0])>=THRESHOLD
                never_counts[branch]=int(np.sum(~np.isfinite(recovered)))
                left_counts[branch]=int(left_censored.sum())
                measured[estimator+'_'+branch+'_left_censored']=left_censored
                recovered[left_censored]=np.nan
                times[branch]=recovered;errors[branch]=recovered-clean[branch]
                measured[estimator+'_'+branch+'_onset_s']=recovered
                measured[estimator+'_'+branch+'_error_s']=errors[branch]
            background_cross=np.array([first_crossing(time,row) for row in bg])
            measured[estimator+'_background_alone_onset_s']=background_cross
            result=dict(branch_onset_error_s={k:describe(v) for k,v in errors.items()},
                        branch_left_censored_count=left_counts,branch_never_crosses_count=never_counts,
                        independent_background_positive_case_advance_s=independent_distribution(times['control'],times['GW']),
                        shared_background_positive_case_advance_s=describe(times['control']-times['GW']),
                        independent_background_42p2s_benchmark_advance_s=independent_distribution(times['control'],times['benchmark_42p2s']),
                        shared_background_42p2s_benchmark_advance_s=describe(times['control']-times['benchmark_42p2s']),
                        background_already_over_threshold_first_minute_count=int(np.sum(bg[:,0]>=THRESHOLD)),
                        background_alone_crossing_count=int(np.isfinite(background_cross).sum()),conditional_background_strata={})
            for name,sel in [('pre_event_baseline_below_B1',baseline<THRESHOLD),
                             ('entire_6h_block_below_B1',np.max(blocks,axis=1)<THRESHOLD)]:
                item=dict(n_blocks=int(sel.sum()),fraction_of_usable=float(sel.mean()))
                if np.any(sel):
                    item['branch_onset_error_s']={k:describe(v[sel]) for k,v in errors.items()}
                    item['independent_background_positive_case_advance_s']=independent_distribution(times['control'][sel],times['GW'][sel])
                    item['independent_background_42p2s_benchmark_advance_s']=independent_distribution(times['control'][sel],times['benchmark_42p2s'][sel])
                result['conditional_background_strata'][name]=item
            stat['timing'][estimator]=result
        measured['background_first_minute_W_m2']=blocks[:,0]
        measured['background_max_W_m2']=np.max(blocks,axis=1)
        np.savez_compressed(OUT/f'goes_timing_samples_{year}.npz',**measured)
        for j in range(len(blocks)): all_measurements.append({k:jsonable(v[j]) for k,v in measured.items()})
        summary['years'][str(year)]=stat
        print(year,'complete blocks',len(blocks),'baseline>=B1',stat['usable_pre_event_baseline_fraction_at_or_above_B1'],flush=True)
    for name,rows in [('goes_all_fixed_blocks.csv',all_block_rows),('goes_timing_samples.csv',all_measurements)]:
        with (OUT/name).open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    np.savez_compressed(OUT/'goes_injected_templates.npz',minute_endpoint_s=time,
                        control_W_m2=control,GW_W_m2=wave,benchmark_42p2s_W_m2=benchmark)
    (OUT/'goes_timing_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    print(json.dumps({y:{'blocks':v['usable_complete_6h_blocks'],
                          'background_above_B1':v['usable_pre_event_baseline_fraction_at_or_above_B1'],
                          'absolute_independent':v['timing']['absolute_B1']['independent_background_positive_case_advance_s'],
                          'increment_independent':v['timing']['baseline_subtracted_B1_increment']['independent_background_positive_case_advance_s']}
                      for y,v in summary['years'].items()},indent=2))

if __name__=='__main__': run()

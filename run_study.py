"""Generate all reproducible synthetic results; run from the repository root."""
from pathlib import Path
from dataclasses import replace
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter
from seismic_lifecycle import Model, gamma_paths, median_capacity, fragility, annual_rate, simulate

OUT=Path(__file__).parent/'results'
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':140,'savefig.dpi':220,'axes.grid':True,'grid.alpha':.2})
m=Model(); n=6000; seed=2026
ages=np.arange(1,51); x=gamma_paths(ages,n,seed,m)
cap=100*median_capacity(x,m)
base=simulate(n=n,seed=seed,m=m)
flex=replace(m,foundation_multiplier=1.2)
flex_result=simulate(n=n,seed=seed,m=flex)
fig,axs=plt.subplots(2,2,figsize=(11,7.7),layout='constrained')
a=axs[0,0]
q=np.quantile(cap,[.05,.5,.95],axis=0)
a.fill_between(np.r_[0,ages],np.r_[4.5,q[0]],np.r_[4.5,q[2]],alpha=.22,label='5–95% deterioration-path range')
a.plot(np.r_[0,ages],np.r_[4.5,q[1]],label='Median');a.set(xlabel='Age (years)',ylabel='Conditional median drift capacity (%)',title='(a) Stochastic deterioration');a.legend(fontsize=8)
a=axs[0,1]; im=np.geomspace(.15,4,140)
for age in (0,10,25,50):
    state=np.zeros(n) if age==0 else x[:,age-1]
    a.plot(im,fragility(im[:,None],state[None,:],m).mean(axis=1),label=f'{age} years')
a.set(xscale='log',xlabel='Spectral acceleration, Sa (g)',ylabel='Limit-state exceedance probability',title='(b) Age-dependent seismic fragility');a.xaxis.set_major_locator(FixedLocator([.2,.5,1,2,4]));a.xaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v:g}'));a.legend(fontsize=8)
a=axs[1,0];mid=(base['time'][1:]+base['time'][:-1])/2
a.plot(mid,base['mean_rate'],label='Reference foundation');a.plot(mid,flex_result['mean_rate'],ls='--',label='20% demand amplification');a.set(xlabel='Age (years)',ylabel='Mean conditional exceedance rate (1/year)',title='(c) Hazard–fragility convolution');a.legend(fontsize=8)
a=axs[1,1];a.plot(base['time'],100*base['pf'],label='Reference foundation');a.plot(flex_result['time'],100*flex_result['pf'],ls='--',label='20% demand amplification');a.set(xlabel='Service time (years)',ylabel='Cumulative first-exceedance probability (%)',title='(d) Life-cycle seismic reliability');a.legend(fontsize=8)
fig.suptitle('Ageing RC bridge column | synthetic seismic reliability benchmark',fontsize=15,fontweight='bold');fig.savefig(OUT/'ageing_fragility_reliability.png');plt.close(fig)
intervals=[10,15,20,25,30,35,40,45,None]
rows=[]; runs={}
for interval in intervals:
    r=base if interval is None else simulate(n=n,seed=seed,interval=interval,m=m)
    runs[interval]=r;rows.append(dict(interval_years='none' if interval is None else interval,**{k:r[k] for k in ('pf_end','pf_mc_se','failure_cost','replacement_cost','cost','cost_mc_se','mean_rate_approx_pf')}))
with (OUT/'policy_tradeoff.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
fig,axs=plt.subplots(1,2,figsize=(11,4.6),layout='constrained')
a=axs[0]
for interval in (10,25,30,None):
    r=runs[interval];a.plot(r['time'],100*r['pf'],label='No replacement' if interval is None else f'Every {interval} years')
a.set(xlabel='Service time (years)',ylabel='Cumulative first-exceedance probability (%)',title='(a) Scheduled perfect replacement');a.legend(fontsize=8)
a=axs[1]
a.axvline(5.,ls='--',color='0.4',lw=1.2,label='Illustrative 5% risk limit')
for i in intervals:
    r=runs[i];a.scatter(100*r['pf_end'],r['cost'],marker='D' if i is None else 'o');a.annotate('None' if i is None else f'{i} yr',(100*r['pf_end'],r['cost']),xytext=(-25,10) if i==25 else (4,-13) if i==30 else (-28,8) if i is None else (4,4),textcoords='offset points',fontsize=8)
a.set(xlabel='50-year first-exceedance probability (%)',ylabel='Expected discounted cost / consequence cost',title='(b) Risk–cost trade-off');a.legend(fontsize=8,loc='upper right')
fig.suptitle('Life-cycle intervention decisions | illustrative costs and perfect renewal',fontsize=14,fontweight='bold');fig.savefig(OUT/'maintenance_risk_tradeoff.png');plt.close(fig)
# Independently evaluate numerical time-step and path-count sensitivity.
checks=[]
for step, count in [(0.5,6000),(0.25,6000),(0.125,6000),(0.25,12000)]:
    r=simulate(dt=step,n=count,seed=seed,m=m);checks.append({'dt_years':step,'paths':count,'pf_end':r['pf_end'],'pf_mc_se':r['pf_mc_se']})
with (OUT/'numerical_checks.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=checks[0].keys());w.writeheader();w.writerows(checks)
best=min(rows,key=lambda r:r['cost']); feasible=[r for r in rows if r['pf_end']+1.96*r['pf_mc_se']<=.05]; constrained=min(feasible,key=lambda r:r['cost']) if feasible else None
print('Cost-only best:',best['interval_years'],'| Risk-screened best:',constrained['interval_years'] if constrained else 'none feasible')
for r in rows: print(r)
print('Foundation scenario:',flex_result['pf_end']);print('Numerical checks:',checks)

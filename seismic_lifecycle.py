"""Illustrative, uncalibrated RC column seismic limit-state reliability benchmark.
No finite-element analyses or empirical bridge data are used.
"""
from dataclasses import dataclass
import numpy as np
from scipy.special import ndtr


@dataclass(frozen=True)
class Model:
    # IM = spectral acceleration in g; demand/capacity = drift ratio (decimal).
    demand_at_ref: float = 0.012
    demand_exponent: float = 1.25
    capacity_initial: float = 0.045
    beta_demand: float = 0.38
    beta_capacity: float = 0.25
    im_ref: float = 0.5
    hazard_ref: float = 0.008
    hazard_exponent: float = 2.4
    gamma_a: float = 0.032
    gamma_b: float = 1.30
    gamma_rate: float = 15.0
    max_capacity_loss: float = 0.65
    demand_degradation: float = 0.25
    foundation_multiplier: float = 1.0

    def __post_init__(self):
        for key, value in vars(self).items():
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f'{key} must be finite and positive')
        if not 0 < self.max_capacity_loss < 1:
            raise ValueError('max_capacity_loss must be between 0 and 1')

    @property
    def beta_im(self):
        return np.hypot(self.beta_demand, self.beta_capacity) / self.demand_exponent


def _nonnegative(x):
    x = np.asarray(x, dtype=float)
    if np.any(~np.isfinite(x)) or np.any(x < 0):
        raise ValueError('Deterioration/age must be finite and non-negative')
    return x


def degradation(x, m=Model()):
    """Monotone bounded fractional drift-capacity reduction, not corrosion mass loss."""
    return -m.max_capacity_loss * np.expm1(-_nonnegative(x))


def median_capacity(x, m=Model()):
    return m.capacity_initial * (1 - degradation(x, m))


def median_im(x, m=Model()):
    """Median Sa threshold conditional on deterioration and foundation scenario."""
    d = degradation(x, m)
    demand = m.demand_at_ref * m.foundation_multiplier * (1 + m.demand_degradation * d)
    return m.im_ref * (median_capacity(x, m) / demand) ** (1 / m.demand_exponent)


def fragility(im, x, m=Model()):
    im = np.asarray(im, dtype=float)
    if np.any(~np.isfinite(im)) or np.any(im <= 0):
        raise ValueError('IM must be finite and positive')
    return ndtr(np.log(im / median_im(x, m)) / m.beta_im)


def annual_rate(x, m=Model()):
    """Exact convolution for power-law hazard and conditional lognormal threshold.
    Hazard annual exceedance rate nu(s)=nu_ref*(s/s_ref)**(-k), all s>0.
    E[nu(S_threshold)] has a closed form; not a calibrated site hazard curve.
    """
    k = m.hazard_exponent
    return m.hazard_ref * (median_im(x, m) / m.im_ref)**(-k) * np.exp(0.5 * (k*m.beta_im)**2)


def gamma_paths(ages, n, seed, m=Model()):
    """Independent gamma-process paths evaluated at strictly increasing positive ages."""
    ages = np.asarray(ages, dtype=float)
    if ages.ndim != 1 or not ages.size or np.any(~np.isfinite(ages)) or np.any(np.diff(np.r_[0., ages]) <= 0):
        raise ValueError('ages must be finite, positive and strictly increasing')
    if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n < 1:
        raise ValueError('n must be a positive integer')
    shapes = m.gamma_a * np.diff(np.r_[0., ages**m.gamma_b])
    return np.cumsum(np.random.default_rng(seed).gamma(shapes, 1/m.gamma_rate, (n, ages.size)), axis=1)


def simulate(horizon=50, dt=0.25, n=6000, seed=2026, interval=None,
             m=Model(), cp=0.035, cf=1., discount=0.02):
    """First seismic drift-limit exceedance, absorbing endpoint, finite horizon.
    Perfect scheduled replacement of surviving column restores age/deterioration;
    independent deterioration increments in new cycles. No replacement at horizon.
    Event-level demand/capacity residuals assumed independently resampled given X.
    Conditional Poisson thinning, midpoint hazard approximation in each step.
    Costs normalised to first-exceedance consequence; no costs after failure.
    """
    if not all(np.isfinite(v) for v in (horizon,dt,cp,cf,discount)) or min(horizon,dt,cp,cf)<=0 or discount<0:
        raise ValueError('invalid horizon, dt, costs or discount')
    steps = round(horizon/dt)
    if not np.isclose(steps*dt,horizon) or steps<1:
        raise ValueError('horizon must be an integer multiple of dt')
    if interval is None:
        cycle = steps
    else:
        if not np.isfinite(interval) or interval<=0:
            raise ValueError('interval must be positive')
        cycle = round(interval/dt)
        if cycle<1 or not np.isclose(cycle*dt,interval):
            raise ValueError('interval must be an integer multiple of dt')
    edges = np.arange(steps+1)*dt
    survival = np.ones(n)
    survival_mean = np.ones(steps+1)
    mean_rate = np.zeros(steps)
    failure_cost = np.zeros(n)
    replacement_cost = np.zeros(n)
    # Deterministically seed each cycle; independent later cycles. Different cycle lengths
    # are not guaranteed to share identical paths.
    for j,start in enumerate(range(0,steps,cycle)):
        length = min(cycle,steps-start)
        x = gamma_paths((np.arange(length)+0.5)*dt,n,np.random.SeedSequence([seed,j]),m)
        rates = annual_rate(x,m)
        for k in range(length):
            i = start+k
            r = rates[:,k]
            mean_rate[i] = r.mean()
            # Integrate discounted first-event density exactly for constant step rate.
            failure_cost += cf*np.exp(-discount*edges[i])*survival*r*(-np.expm1(-(r+discount)*dt))/(r+discount)
            survival *= np.exp(-r*dt)
            survival_mean[i+1] = survival.mean()
        end = start+length
        if end < steps:
            replacement_cost += cp*np.exp(-discount*edges[end])*survival
    pf_paths = 1-survival
    cost_paths = failure_cost+replacement_cost
    return dict(time=edges,pf=1-survival_mean,mean_rate=mean_rate,
                pf_end=float(pf_paths.mean()),pf_mc_se=float(pf_paths.std(ddof=1)/np.sqrt(n)) if n>1 else np.nan,
                failure_cost=float(failure_cost.mean()),replacement_cost=float(replacement_cost.mean()),
                cost=float(cost_paths.mean()),cost_mc_se=float(cost_paths.std(ddof=1)/np.sqrt(n)) if n>1 else np.nan,
                mean_rate_approx_pf=float(-np.expm1(-dt*mean_rate.sum())))

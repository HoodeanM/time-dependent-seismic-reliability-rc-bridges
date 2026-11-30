# Time-dependent seismic fragility and life-cycle reliability of ageing RC bridges

A reproducible **synthetic research benchmark** for a reinforced-concrete bridge column, linking probabilistic seismic drift demand, stochastic deterioration, hazard–fragility convolution and risk-informed intervention decisions. This is a reduced-order analytical model, not a validated bridge assessment or a finite-element simulation.

## Scientific motivation

The workflow extends the methods used in probabilistic seismic assessment of concrete bridges towards stochastic deterioration and finite-horizon life-cycle reliability. It is also relevant to research on risk-based life-cycle management of engineering infrastructure, including the [University of Waterloo research programme](https://uwaterloo.ca/nserc-chair-risk-based-life-cycle-management-engineering-systems/research-program). It is an independent illustrative benchmark; it does not imply collaboration or endorsement by that programme.

## Methodology

### 1. Stochastic deterioration and drift capacity

The non-stationary gamma process X(t) has independent increments with shape a(t₂ᵇ − t₁ᵇ) and rate λ. The dimensionless state X is mapped to bounded capacity reduction d = d_max(1 − exp(−X)). The conditional median drift capacity is C₀(1 − d). This mapping is illustrative, not a physical corrosion model.

### 2. Conditional seismic fragility

Median drift demand is D₀ f(1 + qd)(Sa/Sa₀)ᵖ, where f is a scenario multiplier representing sensitivity to amplified seismic demand. It is not a mechanistic soil–structure interaction model; actual SSI can amplify or reduce demands. For independent normal log-demand and log-capacity residuals, conditional fragility is

$$P(D>C\mid s,X)=\Phi\left(\frac{\ln(s/\theta(X))}{\beta_{IM}}\right),$$

$$\theta(X)=s_0\left[\frac{C_0(1-d)}{D_0 f(1+qd)}\right]^{1/p},\qquad \beta_{IM}=\sqrt{\beta_D^2+\beta_C^2}/p.$$

The residuals are event-level independent marks in this benchmark. Persistent capacity/model uncertainty would instead need to be sampled once per asset/path and conditioned upon in the lifetime calculation. The limit state is a specified drift exceedance, not structural or bridge-system collapse.

### 3. Hazard convolution and lifetime reliability

The synthetic hazard exceedance curve is ν(s) = ν₀(s/s₀)⁻ᵏ for positive spectral acceleration s. Integrating conditional fragility against the hazard-rate measure gives an analytical identity:

$$r(X)=\nu_0(\theta(X)/s_0)^{-k}\exp(k^2\beta_{IM}^2/2).$$

The power law is extrapolated over all positive IM; its total event rate diverges at zero, but the thinned limit-state rate is finite. This is a mathematical benchmark, not a site-specific PSHA. The model assumes an independent Poisson random measure of earthquake events and no cumulative damage from non-exceedance events. Given a deterioration path, the first-exceedance survival probability is exp(−∫r(X(u))du). Marginal lifetime probability is

$$P_f(t)=1-E_X\left[\exp\left(-\int_0^t r(X(u))\,du\right)\right].$$

The integral uses midpoint states of the gamma process. The expectation is estimated across simulated trajectories. In general this differs from 1 − exp(−∫E[r]du), which is an upper bound by Jensen's inequality. The mean conditional rate shown in the figure is averaged over potential deterioration trajectories, not just survivors.

### 4. Scheduled intervention

Scheduled replacement of surviving columns perfectly resets age and deterioration. New cycles have independent gamma-process histories; the first drift-limit exceedance is absorbing, so no costs accrue after it. Replacement at the terminal horizon is excluded. Expected discounted first-exceedance consequence and scheduled replacement costs are integrated conditional on each trajectory, then averaged. The example compares discrete schedules from 10 to 45 years and no replacement, over 50 years. It also screens schedules against an illustrative 5% lifetime exceedance target using the estimate plus 1.96 Monte Carlo standard errors. This is a numerical screening margin, not a confidence bound on model uncertainty or a prescribed safety target. Cost-only and constrained selections are grid minima, not continuous/global optima.

## Results (synthetic)

![Ageing fragility and reliability](results/ageing_fragility_reliability.png)

![Maintenance risk trade-off](results/maintenance_risk_tradeoff.png)

With 6,000 paths and a 0.25-year integration step:

| Scenario | 50-year first drift-limit exceedance probability | Normalised discounted cost |
|---|---:|---:|
| Reference, no replacement | 5.697% | 0.03467 |
| 20% demand amplification, no replacement | 7.986% | Not compared in policy grid |
| Replacement at year 25 | 4.974% | 0.05199 |
| Replacement every 10 years | 4.659% | 0.11473 |

No replacement has the lowest cost among the tested schedules. The 25-year schedule has the lowest cost among schedules passing the illustrative 5% risk screen. All assumptions and coefficients are synthetic; these values should not be interpreted as real bridge performance or maintenance recommendations.

## Reproduce

Python 3.10+; tested locally with NumPy 2.3.5, SciPy 1.17.0 and Matplotlib 3.10.8.

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
python run_study.py
```

- `seismic_lifecycle.py`: deterioration, fragility, convolution, path-conditioned survival and discounted costs.
- `run_study.py`: deterministic seeded simulation, plots, policy and numerical-sensitivity CSVs.
- `tests/test_lifecycle.py`: 17 test cases covering moments, monotonicity, capacity bounds, analytical convolution vs numerical quadrature, constant-hazard survival and cost, intervention, Jensen bound, reproducibility and input checks.
- `results/`: plots, policy table and step/path-count sensitivity checks.
- `.github/workflows/ci.yml`: CI configuration (hosted CI not yet run).

The no-replacement probability ranges from approximately 5.697% to 5.707% in the supplied 0.125–0.5-year/6,000–12,000-path checks. Monte Carlo standard errors do not include epistemic/model-form uncertainty. Numerical verification is distinct from physical validation.

## Default parameters

| Quantity | Value |
|---|---:|
| Reference spectral acceleration | 0.5 g |
| Median drift demand at reference Sa | 1.2% |
| Demand exponent | 1.25 |
| Initial median drift capacity | 4.5% |
| Log-demand / log-capacity residual SD | 0.38 / 0.25 |
| Annual hazard rate at reference Sa | 0.008/year |
| Hazard exponent | 2.4 |
| Gamma shape a, exponent b, rate λ | 0.032, 1.30, 15 |
| Maximum capacity reduction | 65% |
| Demand degradation coefficient | 0.25 |
| Scheduled replacement cost / first-exceedance consequence cost | 0.035 |
| Continuous discount rate | 2%/year |

## Limitations and next research step

No original bridge records, inspection measurements, nonlinear time-history analyses or OpenSees output are included. The demand model is an illustrative power law, not fitted to the author's doctoral dataset. Ground-motion record dependence, repeated subcritical earthquake damage, spatial dependence, actual SSI, system failure modes, parameter calibration, imperfect retrofit and real cost data are excluded. A scientifically meaningful next step is to replace the assumed demand/capacity functions with verified nonlinear OpenSees/OpenSeesPy simulations of aged RC bridge components and to calibrate deterioration using inspection data. A separate site-specific PSHA and model-form uncertainty study would be necessary before engineering application.

## Background reading

- Malekzadeh et al. (2025), *Advances in Bridge Engineering*, [doi:10.1186/s43251-025-00164-6](https://doi.org/10.1186/s43251-025-00164-6). Related research on probabilistic bridge seismic demands; no data from this paper are used here.
- Malekzadeh et al. (2022), *European Journal of Environmental and Civil Engineering*, [doi:10.1080/19648189.2021.1899991](https://doi.org/10.1080/19648189.2021.1899991). Related multi-variable bridge seismic vulnerability research.
- van Noortwijk (2009), *A survey of the application of gamma processes in maintenance*, Reliability Engineering & System Safety 94(1), 2–21.
- Baker (2015), *Efficient analytical fragility function fitting using dynamic structural analysis*, Earthquake Spectra 31(1), 579–599.

from dataclasses import replace
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import norm
import seismic_lifecycle as sl


def test_gamma_moments_and_monotonicity():
    m=sl.Model();t=np.array([5.,20.,50.]);x=sl.gamma_paths(t,30000,2026,m)
    assert np.all(np.diff(x,axis=1)>=0)
    expected=m.gamma_a*t**m.gamma_b/m.gamma_rate
    var=m.gamma_a*t**m.gamma_b/m.gamma_rate**2
    assert np.all(np.abs(x.mean(axis=0)-expected)<5*np.sqrt(var/len(x)))
    assert np.allclose(x.var(axis=0),var,rtol=.07)


def test_capacity_bounded():
    m=sl.Model();c=sl.median_capacity(np.array([0,1,10,100]),m)
    assert c[0]==m.capacity_initial
    assert np.all(np.diff(c)<=0)
    assert np.all(c>=m.capacity_initial*(1-m.max_capacity_loss)-1e-15)


def test_fragility_median_and_ordering():
    x=np.array([0,.1,.5,1]);m=sl.Model()
    assert np.allclose(sl.fragility(sl.median_im(x,m),x,m),.5)
    assert np.all(np.diff(sl.fragility(.8,x,m))>0)
    assert np.all(np.diff(sl.fragility(np.geomspace(.01,100,100),.3,m))>=0)


@pytest.mark.parametrize('x',[0.,.25,1.,3.])
def test_hazard_convolution_against_quadrature(x):
    m=sl.Model();theta=sl.median_im(x,m)
    # independent numerical integration of fragility against hazard-rate density in log IM
    def integrand(z):
        return sl.fragility(np.exp(z),x,m)*m.hazard_exponent*m.hazard_ref*np.exp(-m.hazard_exponent*(z-np.log(m.im_ref)))
    numeric=quad(integrand,np.log(theta)-12,np.log(theta)+20,epsabs=1e-12)[0]
    assert numeric==pytest.approx(sl.annual_rate(x,m),rel=1e-8)


def test_constant_rate_closed_form(monkeypatch):
    monkeypatch.setattr(sl,'gamma_paths',lambda ages,n,seed,m:np.zeros((n,len(ages))))
    m=sl.Model();r=sl.annual_rate(0,m);h=10;d=.02
    out=sl.simulate(horizon=h,n=20,m=m,discount=d)
    assert out['pf_end']==pytest.approx(-np.expm1(-r*h),abs=1e-12)
    assert out['cost']==pytest.approx(r*(-np.expm1(-(r+d)*h))/(r+d),abs=1e-12)
    assert out['mean_rate_approx_pf']==pytest.approx(out['pf_end'],abs=1e-12)
    renew=sl.simulate(horizon=h,n=20,m=m,discount=d,interval=5)
    assert renew['pf_end']==pytest.approx(out['pf_end'],abs=1e-12)
    assert renew['replacement_cost']==pytest.approx(.035*np.exp(-(r+d)*5),abs=1e-12)


def test_lifetime_probability_and_jensen():
    r=sl.simulate(n=800)
    assert r['pf'][0]==0
    assert np.all(np.diff(r['pf'])>=0)
    assert 0<r['pf_end']<=r['mean_rate_approx_pf']<1
    assert r['replacement_cost']==0
    assert r['cost']==pytest.approx(r['failure_cost'])


def test_intervention_and_foundation_scenarios():
    base=sl.simulate(n=1000);renew=sl.simulate(n=1000,interval=20)
    flex=sl.simulate(n=1000,m=replace(sl.Model(),foundation_multiplier=1.2))
    assert renew['pf_end']<base['pf_end']<flex['pf_end']
    assert renew['replacement_cost']>0
    assert renew['cost']==pytest.approx(renew['failure_cost']+renew['replacement_cost'])


def test_reproducibility():
    a=sl.simulate(n=100,seed=7);b=sl.simulate(n=100,seed=7)
    assert np.array_equal(a['pf'],b['pf'])


@pytest.mark.parametrize('kwargs',[{'dt':.3},{'n':0},{'interval':.1},{'discount':-1},{'cp':0}])
def test_invalid_inputs(kwargs):
    with pytest.raises(ValueError):sl.simulate(**kwargs)


def test_invalid_model():
    with pytest.raises(ValueError):sl.Model(max_capacity_loss=1.1)
    with pytest.raises(ValueError):sl.fragility(0,0)
    with pytest.raises(ValueError):sl.gamma_paths([1,1],10,1)

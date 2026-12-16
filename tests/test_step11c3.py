import sys, numpy as np
sys.path.insert(0,'src')
from strandxai.step11c3.analysis import exact_signflip, holm, contrast, cluster_bootstrap

def test_signflip_all_positive():
    # all-positive differences -> only the all-+ and all-- flips reach |mean|
    x=np.array([1.,2.,3.,4.])
    obs,p,n=exact_signflip(x)
    assert n==16 and abs(obs-2.5)<1e-12
    assert abs(p-2/16)<1e-12, p

def test_signflip_symmetric_null():
    x=np.array([1.,-1.,2.,-2.])
    obs,p,_=exact_signflip(x)
    assert abs(obs)<1e-12 and abs(p-1.0)<1e-12   # mean 0 -> every flip has |mean|>=0

def test_signflip_matches_bruteforce_vs_scipy_sign_symmetry():
    rng=np.random.default_rng(0); x=rng.normal(size=10)
    obs,p,n=exact_signflip(x); assert n==1024
    import itertools
    cnt=sum(1 for s in itertools.product([1,-1],repeat=10) if abs(np.dot(s,x)/10)>=abs(obs)-1e-15)
    assert abs(p-cnt/1024)<1e-12

def test_min_attainable_p():
    x=np.arange(1.,15.)              # n=14, all positive
    obs,p,n=exact_signflip(x)
    assert n==16384 and abs(p-2/16384)<1e-12

def test_holm_monotone_and_bounds():
    p=[0.001,0.04,0.03,0.2]
    a=holm(p,['a','b','c','d'])
    assert abs(a['a']-0.004)<1e-12          # 4*0.001
    assert a['c']>=a['a'] and a['b']>=a['c'] and a['d']>=a['b']
    assert all(0<=v<=1 for v in a.values())

def test_contrast_definition():
    d={'Saliency':np.array([1.,2.]),'ISM':np.array([0.,0.]),
       'SQUID-Ridge':np.array([3.,3.]),'SQUID-GE':np.array([0.,0.])}
    assert np.allclose(contrast(d), np.array([1.,2.])-np.array([1.,1.]))

def test_bootstrap_pairs_travel_together():
    # if every method equals the contrast's components identically, resampling
    # must keep per-draw equality -> degenerate CI width 0 for a constant vector
    d={m:np.full(14,0.5) for m in ['Saliency','ISM','SQUID-Ridge','SQUID-GE']}
    C=contrast(d)
    ci,_=cluster_bootstrap(d,C,n_boot=200,seed=1)
    assert abs(ci['Saliency'][0]-0.5)<1e-12 and abs(ci['Saliency'][1]-0.5)<1e-12
    assert abs(ci['contrast'][0])<1e-12 and abs(ci['contrast'][1])<1e-12

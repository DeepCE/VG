"""
Feature ablation: [eps,deg,dist] vs [eps2,deg,dist] vs [eps,eps2,deg,dist]
k_fit=10 fixed, PJM, N_SIM=500.
"""

import io, os, time, warnings
import numpy as np
import pandas as pd
import ray
from minio import Minio

MINIO_EP = os.environ['MINIO_ENDPOINT']
MINIO_AK = os.environ['MINIO_ACCESS_KEY']
MINIO_SK = os.environ['MINIO_SECRET_KEY']
BUCKET   = 'ray-cluster'
DATA_PFX = 'vg-sas/input/'

W_ROLL  = 100
N_LAGS  = 30
N_SIM   = 500
CHUNK   = 32
BATCH   = 25
ALPHA   = 0.3540   # PJM
K_FIT   = 10

OBS = {'std': 0.1799, 'skew': 1.1775, 'kurt': 9.8966, 'acf1': 0.2098}

VARIANTS = ['eps', 'eps2', 'both']


# ---------------------------------------------------------------------------
# MinIO helpers
# ---------------------------------------------------------------------------

def _minio():
    return Minio(MINIO_EP, access_key=MINIO_AK, secret_key=MINIO_SK, secure=False)

def _dl(client, key):
    return np.load(io.BytesIO(client.get_object(BUCKET, key).read()))


# ---------------------------------------------------------------------------
# SAS helpers
# ---------------------------------------------------------------------------

def _sas_logpdf(x, ell, eps, delta):
    z = x / ell
    w = delta * np.arcsinh(z) - eps
    v = np.sinh(w)
    return (-0.5 * np.log(2 * np.pi) - 0.5 * v**2
            + np.log(delta) + np.log(np.cosh(w))
            - 0.5 * np.log(1 + z**2) - np.log(ell))

def _sample_sas(ell, eps, delta, rng_):
    return ell * np.sinh((np.arcsinh(rng_.standard_normal()) + eps) / delta)

def _fit_sas(succ):
    from scipy.optimize import minimize
    fb = (float(np.std(succ)) + 1e-6, 0.0, 0.9)
    if len(succ) < 4:
        return fb
    def nl(p):
        ell = np.exp(p[0]); eps = p[1]; delta = np.exp(p[2]) + 0.1
        try:
            ll = _sas_logpdf(succ, ell, eps, delta)
            return -float(ll.sum()) if np.all(np.isfinite(ll)) else 1e10
        except Exception:
            return 1e10
    ell0 = float(np.std(succ)) + 1e-6
    x0   = [np.log(ell0), float(np.clip(np.mean(succ)/ell0, -1.5, 1.5)),
            np.log(max(0.7, 1e-4))]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res = minimize(nl, x0, method='Nelder-Mead',
                       options={'maxiter': 1000, 'xatol': 1e-5, 'fatol': 1e-5})
    if res.fun > 0.9e10:
        return fb
    return (float(np.exp(res.x[0])),
            float(np.clip(res.x[1], -3, 3)),
            float(np.exp(res.x[2]) + 0.1))


# ---------------------------------------------------------------------------
# NVG helpers
# ---------------------------------------------------------------------------

def _knn(q, F, k):
    d = np.sqrt(((F - q)**2).sum(axis=1))
    return np.argsort(d)[:k]

def _make_pre(W):
    last = W - 1; n = W - 1
    I = np.arange(n)[:, None]; K = np.arange(n)[None, :]
    valid = K > I
    denom = (last - I).astype(float); numer = (K - I).astype(float)
    with np.errstate(divide='ignore', invalid='ignore'):
        frac = np.where(valid, numer / denom, 0.0)
    return {'I': I, 'K': K, 'valid': valid, 'frac': frac, 'last': last}

def _nvg(window, pre):
    y = window; last = pre['last']
    line  = y[pre['I']] + (y[last] - y[pre['I']]) * pre['frac']
    blk   = pre['valid'] & (y[pre['K']] >= line)
    nbr   = np.where(~blk.any(axis=1))[0]
    if len(nbr) == 0:
        return np.array([2., 1., 1.])
    d = last - nbr
    return np.array([float(len(nbr)), float(np.mean(d)), float(np.max(d))])


# ---------------------------------------------------------------------------
# Feature construction
# ---------------------------------------------------------------------------

def _build_feat(eps_obs, variant):
    """Compute feature matrix for all nodes from eps_obs."""
    pre = _make_pre(W_ROLL)
    T = len(eps_obs)
    n = T - 1
    rows = []
    for i in range(n):
        start = max(0, i + 1 - W_ROLL)
        w = eps_obs[start:i + 1]
        if len(w) < W_ROLL:
            w = np.concatenate([np.zeros(W_ROLL - len(w)), w])
        ec = eps_obs[i]
        tp = _nvg(w, pre)
        if variant == 'eps':
            rows.append([ec, tp[0], tp[2]])
        elif variant == 'eps2':
            rows.append([ec**2, tp[0], tp[2]])
        else:  # 'both'
            rows.append([ec, ec**2, tp[0], tp[2]])
    return np.array(rows)


# ---------------------------------------------------------------------------
# Ray remote tasks
# ---------------------------------------------------------------------------

@ray.remote(num_cpus=1)
def pc_chunk(node_indices, eps_obs, feat_norm, k_fit):
    n = len(eps_obs) - 1
    cp = np.zeros((len(node_indices), 3))
    cp[:, 0] = np.std(eps_obs); cp[:, 2] = 0.9
    for ki, i in enumerate(node_indices):
        nn = _knn(feat_norm[i], feat_norm[:n], k_fit + 1)
        nn = nn[nn != i][:k_fit]
        v  = nn[nn < n]
        if len(v) < 4:
            continue
        cp[ki] = list(_fit_sas(eps_obs[v + 1]))
    return node_indices, cp


@ray.remote(num_cpus=1)
def sim_batch(seeds, eps_obs, feat_norm, feat_obs, sas_params, alpha, X0, T, variant):
    fm  = feat_obs.mean(0); fs = feat_obs.std(0) + 1e-8
    pre = _make_pre(W_ROLL); fn_v = feat_norm[:len(sas_params)]

    B  = len(seeds)
    am = np.empty((B, N_LAGS))
    mm = np.empty((B, 3))

    for bi, seed in enumerate(seeds):
        rng_ = np.random.default_rng(int(seed))
        w    = eps_obs[-W_ROLL:].copy()
        Xc   = float(X0)
        es   = np.empty(T)

        for t in range(T):
            ec  = w[-1]
            tp  = _nvg(w, pre)
            if variant == 'eps':
                f = np.array([ec, tp[0], tp[2]])
            elif variant == 'eps2':
                f = np.array([ec**2, tp[0], tp[2]])
            else:  # 'both'
                f = np.array([ec, ec**2, tp[0], tp[2]])
            fn_ = (f - fm) / fs
            j   = int(_knn(fn_, fn_v, 1)[0])
            en  = float(_sample_sas(*sas_params[j], rng_=rng_))
            Xc  = (1 - alpha) * Xc + en
            w   = np.roll(w, -1); w[-1] = en
            es[t] = en

        x2 = es**2; xc = x2 - x2.mean(); n_ = len(xc)
        c0 = float(np.dot(xc, xc)) / n_
        am[bi] = np.array([np.dot(xc[:-k], xc[k:]) / (n_ * c0)
                           for k in range(1, N_LAGS + 1)])
        s = pd.Series(es)
        mm[bi] = [s.std(), s.skew(), float(s.kurt()) + 3]

    return am, mm


# ---------------------------------------------------------------------------
# Per-variant runner
# ---------------------------------------------------------------------------

def run_variant(eps_obs, X0, T, variant):
    t0 = time.time()
    n_nodes = T - 1

    feat_obs = _build_feat(eps_obs, variant)
    fm = feat_obs.mean(0); fs = feat_obs.std(0) + 1e-8
    fn = (feat_obs - fm) / fs

    # Phase 1: SAS params
    chunks = [list(range(i, min(i + CHUNK, n_nodes)))
              for i in range(0, n_nodes, CHUNK)]
    sp = np.zeros((n_nodes, 3)); sp[:, 0] = np.std(eps_obs); sp[:, 2] = 0.9
    for idx, cp in ray.get([pc_chunk.remote(ch, eps_obs, fn, K_FIT)
                             for ch in chunks]):
        for ki, i in enumerate(idx):
            sp[i] = cp[ki]

    # Phase 2: simulate
    batches = [[s for s in range(b * BATCH, min((b + 1) * BATCH, N_SIM))]
               for b in range((N_SIM + BATCH - 1) // BATCH)]
    al, ml = [], []
    for am, mm in ray.get([sim_batch.remote(b, eps_obs, fn, feat_obs,
                                             sp, ALPHA, X0, T, variant)
                            for b in batches]):
        al.append(am); ml.append(mm)

    acf_all = np.vstack(al)
    mom_all = np.vstack(ml)

    elapsed = time.time() - t0
    print(f'\n=== Variant: {variant} ({elapsed:.1f}s) ===')
    hdr = f"  {'moment':>6}  {'obs':>8}  {'median':>8}  {'p5':>8}  {'p95':>8}  {'inside':>7}"
    print(hdr)
    print('  ' + '-' * (len(hdr) - 2))

    for lbl, col, ov in [('std', 0, OBS['std']), ('skew', 1, OBS['skew']),
                          ('kurt', 2, OBS['kurt'])]:
        arr = mom_all[:, col]
        med = float(np.median(arr))
        p5  = float(np.percentile(arr, 5))
        p95 = float(np.percentile(arr, 95))
        ins = 'YES *' if p5 <= ov <= p95 else 'NO'
        print(f'  {lbl:>6}  {ov:8.4f}  {med:8.4f}  {p5:8.4f}  {p95:8.4f}  {ins}')

    arr = acf_all[:, 0]; ov = OBS['acf1']
    med = float(np.median(arr))
    p5  = float(np.percentile(arr, 5))
    p95 = float(np.percentile(arr, 95))
    ins = 'YES *' if p5 <= ov <= p95 else 'NO'
    print(f'  {"ACF1":>6}  {ov:8.4f}  {med:8.4f}  {p5:8.4f}  {p95:8.4f}  {ins}')


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ray.init(address='auto')
    client  = _minio()
    eps_obs = _dl(client, DATA_PFX + 'PJM_eps.npy')
    X0      = float(_dl(client, DATA_PFX + 'PJM_X0.npy'))
    T       = len(eps_obs)

    print(f'Feature ablation -- PJM, k_fit={K_FIT}, N_SIM={N_SIM}, T={T}')

    for v in VARIANTS:
        run_variant(eps_obs, X0, T, v)

    print('\nDone.')


if __name__ == '__main__':
    main()

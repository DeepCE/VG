"""
Sensitivity analysis: k ∈ {10, 20, 30, 50}, PUN + PJM.
Same pipeline as sas_final_job.py (eps2 features, window-based, N_SIM=500).
Uploads results/sensitivity_coverage.npy and sensitivity_coverage.csv to MinIO.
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
OUT_PFX  = 'vg-sas/output/final/'

W_ROLL = 100
N_LAGS = 30
N_SIM  = 500
CHUNK  = 32
BATCH  = 25

K_VALS = [10, 20, 30, 50]
ALPHA  = {'PUN': 0.2857, 'PJM': 0.3540}


# ---------------------------------------------------------------------------
# MinIO helpers
# ---------------------------------------------------------------------------

def _minio():
    return Minio(MINIO_EP, access_key=MINIO_AK, secret_key=MINIO_SK, secure=False)

def _dl(client, key):
    return np.load(io.BytesIO(client.get_object(BUCKET, key).read()))

def _ul_bytes(client, data, key, content_type):
    client.put_object(BUCKET, key, io.BytesIO(data),
                      length=len(data), content_type=content_type)


# ---------------------------------------------------------------------------
# SAS helpers (identical to sas_final_job.py)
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
# NVG helpers (identical to sas_final_job.py)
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
    line = y[pre['I']] + (y[last] - y[pre['I']]) * pre['frac']
    blk  = pre['valid'] & (y[pre['K']] >= line)
    nbr  = np.where(~blk.any(axis=1))[0]
    if len(nbr) == 0:
        return np.array([2., 1., 1.])
    d = last - nbr
    return np.array([float(len(nbr)), float(np.mean(d)), float(np.max(d))])

def _acf_sq(x, nlags=30):
    x2 = x**2; xc = x2 - x2.mean(); n = len(xc)
    c0 = float(np.dot(xc, xc)) / n
    if c0 == 0:
        return np.zeros(nlags)
    return np.array([float(np.dot(xc[:-k], xc[k:])) / (n * c0)
                     for k in range(1, nlags + 1)])

def _build_feat(eps_obs):
    pre = _make_pre(W_ROLL)
    n = len(eps_obs) - 1
    rows = []
    for i in range(n):
        start = max(0, i + 1 - W_ROLL)
        w = eps_obs[start:i + 1]
        if len(w) < W_ROLL:
            w = np.concatenate([np.zeros(W_ROLL - len(w)), w])
        ec = eps_obs[i]
        tp = _nvg(w, pre)
        rows.append([ec**2, tp[0], tp[2]])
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
def sim_batch(seeds, eps_obs, feat_norm, feat_obs, sas_params, alpha, X0, T):
    fm  = feat_obs.mean(0); fs = feat_obs.std(0) + 1e-8
    pre = _make_pre(W_ROLL); fn_v = feat_norm[:len(sas_params)]
    B   = len(seeds)
    am  = np.empty((B, N_LAGS))
    mm  = np.empty((B, 3))

    for bi, seed in enumerate(seeds):
        rng_ = np.random.default_rng(int(seed))
        w    = eps_obs[-W_ROLL:].copy()
        Xc   = float(X0)
        es   = np.empty(T)

        for t in range(T):
            ec  = w[-1]
            tp  = _nvg(w, pre)
            f   = np.array([ec**2, tp[0], tp[2]])
            fn_ = (f - fm) / fs
            j   = int(_knn(fn_, fn_v, 1)[0])
            en  = float(_sample_sas(*sas_params[j], rng_=rng_))
            Xc  = (1 - alpha) * Xc + en
            w   = np.roll(w, -1); w[-1] = en
            es[t] = en

        am[bi] = _acf_sq(es, N_LAGS)
        s = pd.Series(es)
        mm[bi] = [s.std(), s.skew(), float(s.kurt()) + 3]

    return am, mm


# ---------------------------------------------------------------------------
# Run one (market, k) combination
# ---------------------------------------------------------------------------

def run_one(market, k_fit, eps_obs, X0, feat_obs, fn):
    t0      = time.time()
    alpha   = ALPHA[market]
    T       = len(eps_obs)
    n_nodes = T - 1

    obs_std  = float(pd.Series(eps_obs).std())
    obs_skew = float(pd.Series(eps_obs).skew())
    obs_kurt = float(pd.Series(eps_obs).kurt()) + 3.0
    obs_acf1 = float(_acf_sq(eps_obs, 1)[0])

    # Phase 1: SAS params
    chunks = [list(range(i, min(i + CHUNK, n_nodes)))
              for i in range(0, n_nodes, CHUNK)]
    sp = np.zeros((n_nodes, 3)); sp[:, 0] = np.std(eps_obs); sp[:, 2] = 0.9
    for idx, cp in ray.get([pc_chunk.remote(ch, eps_obs, fn, k_fit)
                             for ch in chunks]):
        for ki, i in enumerate(idx):
            sp[i] = cp[ki]

    # Phase 2: simulate
    batches = [[s for s in range(b * BATCH, min((b + 1) * BATCH, N_SIM))]
               for b in range((N_SIM + BATCH - 1) // BATCH)]
    al, ml = [], []
    for am, mm in ray.get([sim_batch.remote(b, eps_obs, fn, feat_obs,
                                             sp, alpha, X0, T)
                            for b in batches]):
        al.append(am); ml.append(mm)
    acf_all = np.vstack(al)
    mom_all = np.vstack(ml)

    # Coverage
    obs_vals = [obs_std, obs_skew, obs_kurt, obs_acf1]
    labels   = ['std', 'skew', 'kurt', 'ACF1']
    arrs     = [mom_all[:, 0], mom_all[:, 1], mom_all[:, 2], acf_all[:, 0]]

    row = {'market': market, 'k': k_fit}
    for lbl, arr, ov in zip(labels, arrs, obs_vals):
        p5  = float(np.percentile(arr,  5))
        p95 = float(np.percentile(arr, 95))
        row[lbl] = 'YES' if p5 <= ov <= p95 else 'NO'
        row[f'{lbl}_med'] = float(np.median(arr))
        row[f'{lbl}_p5']  = p5
        row[f'{lbl}_p95'] = p95
        row[f'{lbl}_obs'] = ov

    elapsed = time.time() - t0
    print(f'  [{market}  k={k_fit:2d}]  '
          f'std={row["std"]}  skew={row["skew"]}  '
          f'kurt={row["kurt"]}  ACF1={row["ACF1"]}  '
          f'({elapsed:.0f}s)')
    return row


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ray.init(address='auto')
    client = _minio()

    print(f'Sensitivity k={K_VALS}, PUN+PJM, N_SIM={N_SIM}')

    # Precompute features once per market (same for all k)
    market_data = {}
    for market in ['PUN', 'PJM']:
        eps_obs = _dl(client, DATA_PFX + f'{market}_eps.npy')
        X0      = float(_dl(client, DATA_PFX + f'{market}_X0.npy'))
        feat_obs = _build_feat(eps_obs)
        fm = feat_obs.mean(0); fs = feat_obs.std(0) + 1e-8
        fn = (feat_obs - fm) / fs
        market_data[market] = (eps_obs, X0, feat_obs, fn)
        print(f'  [{market}] features built (T={len(eps_obs)})')

    # Run all combinations
    rows = []
    for market in ['PUN', 'PJM']:
        eps_obs, X0, feat_obs, fn = market_data[market]
        for k_fit in K_VALS:
            row = run_one(market, k_fit, eps_obs, X0, feat_obs, fn)
            rows.append(row)

    # Build and upload CSV
    df = pd.DataFrame(rows)
    print('\n' + '=' * 65)
    print(df[['market', 'k', 'std', 'skew', 'kurt', 'ACF1']].to_string(index=False))
    print('=' * 65)

    csv_bytes = df.to_csv(index=False).encode()
    _ul_bytes(client, csv_bytes, OUT_PFX + 'sensitivity_coverage.csv',
              'text/csv')
    print(f'\nUploadato: {OUT_PFX}sensitivity_coverage.csv')
    print('Done.')


if __name__ == '__main__':
    main()

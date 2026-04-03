"""
Ray job — Figure 5: simulated detrended price paths (topological SAS).
Uses the same SAS pipeline as sas_final_job.py.
Saves fig5_paths.png to MinIO vg-sas/output/final/fig5_paths.png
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
N_SIM  = 30
CHUNK  = 32
BATCH  = 15
K_FIT  = 10

ALPHA  = {'PUN': 0.2857, 'PJM': 0.3540}


# ---------------------------------------------------------------------------
# MinIO helpers
# ---------------------------------------------------------------------------

def _minio():
    return Minio(MINIO_EP, access_key=MINIO_AK, secret_key=MINIO_SK, secure=False)

def _dl(client, key):
    return np.load(io.BytesIO(client.get_object(BUCKET, key).read()))

def _ul_png(client, png_bytes, key):
    client.put_object(BUCKET, key, io.BytesIO(png_bytes),
                      length=len(png_bytes), content_type='image/png')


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
    """Returns (paths_X, eps_all): shapes (B, T+1) and (B, T)."""
    fm   = feat_obs.mean(0); fs = feat_obs.std(0) + 1e-8
    pre  = _make_pre(W_ROLL); fn_v = feat_norm[:len(sas_params)]
    B    = len(seeds)
    px   = np.empty((B, T + 1))
    ea   = np.empty((B, T))

    for bi, seed in enumerate(seeds):
        rng_ = np.random.default_rng(int(seed))
        w    = eps_obs[-W_ROLL:].copy()
        Xc   = float(X0)
        px[bi, 0] = Xc

        for t in range(T):
            ec  = w[-1]
            tp  = _nvg(w, pre)
            f   = np.array([ec**2, tp[0], tp[2]])
            fn_ = (f - fm) / fs
            j   = int(_knn(fn_, fn_v, 1)[0])
            en  = float(_sample_sas(*sas_params[j], rng_=rng_))
            Xc  = (1 - alpha) * Xc + en
            w   = np.roll(w, -1); w[-1] = en
            px[bi, t + 1] = Xc
            ea[bi, t]     = en

    return px, ea


# ---------------------------------------------------------------------------
# Per-market runner
# ---------------------------------------------------------------------------

def run_market(market, eps_obs, X0):
    t0      = time.time()
    alpha   = ALPHA[market]
    T       = len(eps_obs)
    n_nodes = T - 1

    feat_obs = _build_feat(eps_obs)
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
    print(f'  [{market}] Phase 1 done in {time.time()-t0:.1f}s')

    # Phase 2: simulate
    batches = [[s for s in range(b * BATCH, min((b + 1) * BATCH, N_SIM))]
               for b in range((N_SIM + BATCH - 1) // BATCH)]
    pl, el = [], []
    for px, ea in ray.get([sim_batch.remote(b, eps_obs, fn, feat_obs,
                                             sp, alpha, X0, T)
                            for b in batches]):
        pl.append(px); el.append(ea)
    paths_X  = np.vstack(pl)   # (N_SIM, T+1)
    eps_all  = np.vstack(el)   # (N_SIM, T)
    print(f'  [{market}] Phase 2 done in {time.time()-t0:.1f}s')

    return paths_X, eps_all, T, alpha


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

def _make_figure(results):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(2, 1, figsize=(12, 7),
                             gridspec_kw={'hspace': 0.42})

    for row, market in enumerate(['PUN', 'PJM']):
        paths_X, eps_all, T, alpha = results[market]
        eps_obs = results[market + '_eps']

        X_obs   = results[market + '_Xobs']
        obs_max = float(np.max(X_obs[-T:]))
        obs_min = float(np.min(X_obs[-T:]))

        scores = np.empty(N_SIM)
        for s in range(N_SIM):
            s_max = float(np.max(paths_X[s]))
            s_min = float(np.min(paths_X[s]))
            scores[s] = (((s_max - obs_max) / (abs(obs_max) + 1e-9))**2 +
                         ((s_min - obs_min) / (abs(obs_min) + 1e-9))**2)

        idx_best = int(np.argmin(scores))   # single most similar path

        ax    = axes[row]
        t_sim = np.arange(T + 1)

        # All other paths: very thin, light grey
        for s in range(N_SIM):
            if s != idx_best:
                ax.plot(t_sim, paths_X[s], color='#aaaaaa', lw=0.4,
                        alpha=0.5, zorder=2)

        # Most similar path
        ax.plot(t_sim, paths_X[idx_best], color='steelblue', lw=1.2,
                alpha=0.9, zorder=4, label='Most similar simulated path')

        # Observed series
        ax.plot(np.arange(T), X_obs[-T:], color='black', lw=1.8,
                zorder=6, label='Observed $X_t$')

        ax.set_ylabel(r'$X_t$', fontsize=10)
        ax.set_xlabel('Time step', fontsize=10)
        title_map = {'PUN': 'PUN (Italy)', 'PJM': 'PJM West Hub (US)'}
        ax.set_title(f'{title_map[market]} — topological SAS simulation  '
                     r'[$\mathbf{f}_t = (\varepsilon_t^2,\,d_t^-,\,\ell_t^-)$, $k=10$]',
                     fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(True, alpha=0.2)
        ax.legend(fontsize=8, loc='upper left')
        obs_range = obs_max - obs_min
        margin    = 0.5 * obs_range
        ax.set_ylim(obs_min - margin, obs_max + margin)

    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, dpi=180, bbox_inches='tight', format='png')
    plt.close()
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ray.init(address='auto')
    client = _minio()

    print(f'Fig5 paths job -- SAS eps2 features, k={K_FIT}, N_SIM={N_SIM}')

    results = {}
    for market in ['PUN', 'PJM']:
        eps_obs = _dl(client, DATA_PFX + f'{market}_eps.npy')
        X0      = float(_dl(client, DATA_PFX + f'{market}_X0.npy'))
        X_obs   = _dl(client, DATA_PFX + f'{market}_Xobs.npy')

        paths_X, eps_all, T_run, alp = run_market(market, eps_obs, X0)
        results[market]           = (paths_X, eps_all, T_run, alp)
        results[market + '_eps']  = eps_obs
        results[market + '_Xobs'] = X_obs

    png = _make_figure(results)
    _ul_png(client, png, OUT_PFX + 'fig5_paths.png')
    print(f'\nSalvato: {OUT_PFX}fig5_paths.png')
    print('Done.')


if __name__ == '__main__':
    main()

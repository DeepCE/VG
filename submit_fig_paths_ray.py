"""
submit_fig_paths_ray.py — Lancia fig_paths_sas_job.py sul Ray cluster.
Carica X_obs (serie detrended locale) su MinIO prima di lanciare il job.

Uso:
  py -3.11 code/submit_fig_paths_ray.py
"""

import base64, json, urllib.request, time, os, io, sys
import numpy as np

RAY_URL  = os.environ['RAY_URL']
MINIO_EP = os.environ['MINIO_ENDPOINT']
MINIO_AK = os.environ['MINIO_ACCESS_KEY']
MINIO_SK = os.environ['MINIO_SECRET_KEY']
BUCKET   = 'ray-cluster'
DATA_PFX = 'vg-sas/input/'
OUT_PFX  = 'vg-sas/output/final/'

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR  = os.path.join(CODE_DIR, '..', 'results', 'final')
os.makedirs(OUT_DIR, exist_ok=True)


def _minio():
    from minio import Minio
    return Minio(MINIO_EP, access_key=MINIO_AK, secret_key=MINIO_SK, secure=False)


def upload_xobs():
    """Carica X_obs (serie detrended) su MinIO per entrambi i mercati."""
    sys.path.insert(0, CODE_DIR)
    from preprocessing import preprocess
    from innovations import compute_innovations, ALPHA_TCN

    client = _minio()
    for market in ['PUN', 'PJM']:
        alpha    = ALPHA_TCN[market]
        data     = preprocess(market)
        X_obs    = data['detrended'].values          # lunghezza T_data
        eps      = compute_innovations(data['detrended'], alpha)
        # Allineamento: X_obs[1:] corrisponde a eps (T_data-1 elementi)
        # Salviamo X_obs[1:] per avere stessa lunghezza di eps
        X_obs_aligned = X_obs[1:]
        buf = io.BytesIO(); np.save(buf, X_obs_aligned); buf.seek(0)
        client.put_object(BUCKET, DATA_PFX + f'{market}_Xobs.npy',
                          buf, length=buf.getbuffer().nbytes,
                          content_type='application/octet-stream')
        print(f'  uploaded {market}_Xobs.npy  (len={len(X_obs_aligned)})')


def submit_job():
    script_path = os.path.join(CODE_DIR, 'fig_paths_sas_job.py')
    with open(script_path, 'rb') as f:
        b64 = base64.b64encode(f.read()).decode()

    payload = json.dumps({
        'entrypoint': (
            f'python -c "import base64; exec(base64.b64decode(\'{b64}\').decode())"'
        ),
        'runtime_env': {'pip': ['minio', 'scipy', 'matplotlib']},
        'entrypoint_num_cpus': 2,
        'metadata': {'job_name': 'fig5-paths-sas'},
    }).encode()

    req = urllib.request.Request(
        f'{RAY_URL}/api/jobs/',
        data=payload,
        headers={'Content-Type': 'application/json'},
        method='POST',
    )
    with urllib.request.urlopen(req) as r:
        job_id = json.loads(r.read())['job_id']

    print(f'Job sottomesso: {job_id}')
    return job_id


def poll_job(job_id, interval=20):
    print(f'Polling ogni {interval}s ...')
    while True:
        time.sleep(interval)
        with urllib.request.urlopen(f'{RAY_URL}/api/jobs/{job_id}') as r:
            info = json.loads(r.read())
        status = info['status']
        msg    = info.get('message', '')[:80]
        print(f'  [{time.strftime("%H:%M:%S")}] {status}  {msg}')
        if status in ('SUCCEEDED', 'FAILED', 'STOPPED'):
            return status


def download_results():
    client    = _minio()
    key       = OUT_PFX + 'fig5_paths.png'
    local_png = os.path.join(OUT_DIR, 'fig5_paths.png')
    client.fget_object(BUCKET, key, local_png)
    print(f'Download completato: {local_png}')


if __name__ == '__main__':
    print('=' * 55)
    print('Fig5 paths — Ray job submission')
    print('=' * 55)

    print('Upload X_obs su MinIO ...')
    upload_xobs()

    job_id = submit_job()
    status = poll_job(job_id, interval=20)

    if status == 'SUCCEEDED':
        download_results()
        print('\nFigura salvata in results/final/fig5_paths.png')
    else:
        with urllib.request.urlopen(
                f'{RAY_URL}/api/jobs/{job_id}/logs') as r:
            logs = json.loads(r.read()).get('logs', '')
        print(f'\nJob {status}. Ultimi log:\n{logs[-2000:]}')

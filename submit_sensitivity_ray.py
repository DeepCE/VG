"""
submit_sensitivity_ray.py — Lancia sas_sensitivity_job.py sul Ray cluster.
Dati (eps, X0) già su MinIO da sas_final_job.py.

Uso:
  py -3.11 code/submit_sensitivity_ray.py
"""

import base64, json, urllib.request, time, os, io
import pandas as pd

RAY_URL  = os.environ['RAY_URL']
MINIO_EP = os.environ['MINIO_ENDPOINT']
MINIO_AK = os.environ['MINIO_ACCESS_KEY']
MINIO_SK = os.environ['MINIO_SECRET_KEY']
BUCKET   = 'ray-cluster'
OUT_PFX  = 'vg-sas/output/final/'

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR  = os.path.join(CODE_DIR, '..', 'results', 'final')
os.makedirs(OUT_DIR, exist_ok=True)


def _minio():
    from minio import Minio
    return Minio(MINIO_EP, access_key=MINIO_AK, secret_key=MINIO_SK, secure=False)


def submit_job():
    script_path = os.path.join(CODE_DIR, 'sas_sensitivity_job.py')
    with open(script_path, 'rb') as f:
        b64 = base64.b64encode(f.read()).decode()

    payload = json.dumps({
        'entrypoint': (
            f'python -c "import base64; exec(base64.b64decode(\'{b64}\').decode())"'
        ),
        'runtime_env': {'pip': ['minio', 'scipy']},
        'entrypoint_num_cpus': 2,
        'metadata': {'job_name': 'sas-sensitivity'},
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
    client = _minio()
    local  = os.path.join(OUT_DIR, 'sensitivity_coverage.csv')
    client.fget_object(BUCKET, OUT_PFX + 'sensitivity_coverage.csv', local)
    print(f'Download: {local}')
    df = pd.read_csv(local)
    print('\n' + '=' * 55)
    print(df[['market', 'k', 'std', 'skew', 'kurt', 'ACF1']].to_string(index=False))
    print('=' * 55)


if __name__ == '__main__':
    print('=' * 55)
    print('SAS sensitivity k={10,20,30,50} — Ray job submission')
    print('=' * 55)

    job_id = submit_job()
    status = poll_job(job_id, interval=20)

    if status == 'SUCCEEDED':
        download_results()
    else:
        with urllib.request.urlopen(
                f'{RAY_URL}/api/jobs/{job_id}/logs') as r:
            logs = json.loads(r.read()).get('logs', '')
        print(f'\nJob {status}. Ultimi log:\n{logs[-2000:]}')

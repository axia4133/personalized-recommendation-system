"""Measure exact retrieval and real HTTP latency without rating targets.

The deterministic workload samples historical eligible users, not ranking_users.
Full-sort agreement measures retrieval fidelity, not positive-rating Recall@K.
"""

import argparse
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
from time import perf_counter,sleep
from contextlib import contextmanager

import httpx
import numpy as np

from src.serving.bundle import Bundle,file_sha256
from src.serving.retrieval import Recommender,top_k_positions


ROOT=Path(__file__).resolve().parents[2]


def latency_summary(values):
    values=np.asarray(values,dtype=np.float64)
    if len(values)==0 or not np.isfinite(values).all() or np.any(values<0):
        raise ValueError('Latency samples must be nonempty, finite and nonnegative')
    return {'requests':len(values),'mean_ms':float(values.mean()),'p50_ms':float(np.quantile(values,.5)),
            'p95_ms':float(np.quantile(values,.95)),'p99_ms':float(np.quantile(values,.99)),
            'minimum_ms':float(values.min()),'maximum_ms':float(values.max())}


def exact_ids(service,user,k,full_sort=False):
    row=service.user_row(user);scores=service.scores(row)
    if full_sort:
        available=np.ones(len(scores),dtype=bool);available[service.bundle.seen(row)]=False
        eligible=np.flatnonzero(available)
        positions=eligible[np.lexsort((service.bundle.movie_ids[eligible],-scores[eligible]))[:k]]
    else:
        positions=top_k_positions(scores,service.bundle.movie_ids,service.bundle.seen(row),k)
    return service.bundle.movie_ids[positions].astype(int).tolist()


def wait_ready(url,process=None,timeout=30):
    deadline=perf_counter()+timeout
    while perf_counter()<deadline:
        if process is not None and process.poll() is not None:raise RuntimeError('Native API exited before readiness')
        try:
            response=httpx.get(url+'/health',timeout=1,trust_env=False)
            if response.status_code==200:return response.json()
        except httpx.HTTPError:pass
        sleep(.05)
    raise TimeoutError('API did not become ready')


@contextmanager
def native_server(bundle_path):
    with socket.socket() as listener:
        listener.bind(('127.0.0.1',0));port=listener.getsockname()[1]
    environment={**os.environ,'RECSYS_BUNDLE_PATH':str(Path(bundle_path).resolve())}
    process=subprocess.Popen([sys.executable,'-m','uvicorn','src.serving.api:app','--host','127.0.0.1',
                              '--port',str(port),'--workers','1','--no-access-log'],cwd=ROOT,env=environment,
                             stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    started=perf_counter()
    try:
        url=f'http://127.0.0.1:{port}'
        health=wait_ready(url,process)
        yield url,health,(perf_counter()-started)*1000,process.pid
    finally:
        process.terminate()
        try:process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill();process.wait()


def measure(bundle,url,label,samples=100,repeats=3,k=20,seed=42):
    if type(samples) is not int or samples<1 or type(repeats) is not int or repeats<1:
        raise ValueError('Workload sizes must be positive integers')
    if not 1<=k<=bundle.manifest['maximum_k']:raise ValueError('K exceeds the serving contract')
    supported=bundle.supported_users
    if len(supported)==0:raise ValueError('No eligible users to benchmark')
    users=np.random.default_rng(seed).choice(supported,size=min(samples,len(supported)),replace=False).astype(int).tolist()
    service=Recommender(bundle)
    golden={u:exact_ids(service,u,k) for u in users}
    selection=[];sorting=[]
    for repeat in range(repeats):
        for index,user in enumerate(users):
            # Alternate order to reduce fixed warm/order bias between methods.
            methods=[False,True] if (repeat+index)%2==0 else [True,False]
            for full_sort in methods:
                started=perf_counter();actual=exact_ids(service,user,k,full_sort)
                (sorting if full_sort else selection).append((perf_counter()-started)*1000)
                if actual!=golden[user]:raise ValueError('Exact selection differs from the full-sort oracle')
    http_times=[];maximum_score_difference=0.0
    with httpx.Client(base_url=url,timeout=10,trust_env=False) as client:
        health=client.get('/health');health.raise_for_status();health=health.json()
        if health['model_version']!=bundle.manifest['model_id'] or health['as_of_utc']!=bundle.manifest['as_of_utc']:
            raise ValueError('HTTP server serves a different model or snapshot')
        for user in users[:min(10,len(users))]:
            response=client.get(f'/recommendations/{user}',params={'k':k});response.raise_for_status()
        for repeat in range(repeats):
            for user in users:
                started=perf_counter();response=client.get(f'/recommendations/{user}',params={'k':k})
                response.raise_for_status();result=response.json();http_times.append((perf_counter()-started)*1000)
                actual=[row['movie_id'] for row in result['recommendations']]
                if actual!=golden[user]:raise ValueError('HTTP ranking differs from the portable exact oracle')
                scores=service.scores(service.user_row(user))
                positions=np.searchsorted(bundle.movie_ids,actual)
                delta=np.max(np.abs(scores[positions]-[row['score'] for row in result['recommendations']]),initial=0)
                maximum_score_difference=max(maximum_score_difference,float(delta))
                if delta>1e-10:raise ValueError('HTTP score differs from portable float64 accumulation')
        checks={}
        for name,path in [('invalid_user','/recommendations/0'),('unknown_user','/recommendations/2147483647'),
                          ('invalid_k',f'/recommendations/{users[0]}?k=101')]:
            checks[name]=client.get(path).status_code
    return {'status':'completed','label':label,'scope':'Local warmed single-concurrency timing, not production capacity or recommendation-quality evaluation',
        'workload':{'users':len(users),'repeats':repeats,'k':k,'seed':seed,'concurrency':1,'http_warmup_requests':min(10,len(users)),
                    'population':'Uniform sample of all eligible historical users, never future-label-conditioned'},
        'exact_partition':latency_summary(selection),'exact_full_sort_reference':latency_summary(sorting),
        'http_end_to_end':latency_summary(http_times),'full_sort_and_http_rank_agreement':True,
        'maximum_http_score_difference':maximum_score_difference,'http_error_contract':checks,'health':health,
        'ann_decision':{'implemented':False,'reason':'Exact catalog scoring evaluated first; ANN would add approximation/operational cost',
                        'local_p95_budget_ms':100,'budget_met':latency_summary(http_times)['p95_ms']<100},
        'environment':{'python':platform.python_version(),'numpy':np.__version__,'httpx':httpx.__version__,
            'system':platform.platform(),'machine':platform.machine(),'cpu_count':os.cpu_count(),
            'thread_environment':{name:os.environ.get(name) for name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS']}},
        'benchmark_code_sha256':file_sha256(Path(__file__)),'heldout_labels_read':False,'model_changed':False}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle',type=Path,default=ROOT/'artifacts/serving/pre20220101-v1')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--url',help='Existing API URL; absent starts/stops a native local server')
    parser.add_argument('--label',default='native')
    parser.add_argument('--samples',type=int,default=100)
    parser.add_argument('--repeats',type=int,default=3)
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError('Benchmark report exists')
    started=perf_counter();bundle=Bundle.load(args.bundle);load_ms=(perf_counter()-started)*1000
    try:
        if args.url:
            wait_ready(args.url)
            report=measure(bundle,args.url,args.label,args.samples,args.repeats)
        else:
            with native_server(args.bundle) as (url,health,startup,pid):
                report=measure(bundle,url,args.label,args.samples,args.repeats)
                report['native_startup_to_ready_ms']=startup
                rss=subprocess.check_output(['ps','-o','rss=','-p',str(pid)],text=True).strip()
                report['native_warm_rss_bytes']=int(rss)*1024
                report['rss_scope']='Current warmed process RSS from ps, not peak; includes mapped resident pages'
        report['client_bundle_load_validate_ms']=load_ms
        report['bundle_manifest_sha256']=file_sha256(args.bundle/'manifest.json')
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with args.output.open('x') as stream:json.dump(report,stream,indent=2,allow_nan=False);stream.write('\n')
        print(json.dumps({name:report[name] for name in ['label','exact_partition','http_end_to_end','ann_decision']},indent=2))
    finally:bundle.close()


if __name__=='__main__':main()

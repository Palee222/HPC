"""Recompute report comparisons directly from the archived SciTech records."""
import csv, json, statistics, math
from pathlib import Path
root = Path(__file__).resolve().parents[1]
def read(p):
    return json.loads(p.read_text())
def require(ok, path):
    if not ok:
        raise ValueError(f"Inconsistent evidence: {path}")
bench = root / 'results/parallel/bench_20261213_121657'
rows = list(csv.DictReader((bench/'measurements.csv').read_text().splitlines()))
scale = list(csv.DictReader((bench/'scaling.csv').read_text().splitlines()))
require(len(rows)==45 and len(scale)==15, bench)
times = {}
for r in rows:
    mode, ranks, threads, rep = [r[k] for k in ('mode','ranks','threads','repeat')]
    path = bench/f'raw/{mode}_r{ranks}_t{threads}/run{rep}'
    require('PASS: 203769 rows' in path.with_suffix('.log').read_text(),path)
    timing = read(path.with_suffix('.meta.json'))['timings_sec']
    require(timing['total']==float(r['elapsed_seconds']),path)
    key = mode, int(ranks)*int(threads)
    group = times.setdefault(key,{})
    require(rep not in group,path)
    group[rep]=timing
def med(mode,n,k='total'):
    runs=times[mode,n]
    require(set(runs)=={'1','2','3'},(mode,n))
    return statistics.median(v[k] for v in runs.values())
for row in scale:
    m,n=row['mode'],int(row['total_cpus'])
    t=med(m,n)
    s=med(m,1)/t
    for field,v in zip(('median_seconds','speedup','efficiency'),(t,s,s/n)):
        require(abs(float(row[field])-v)<1e-9,row)
print('45 recorded parity passes and 15 scaling summaries verified')
def compare(label,a,b):
    print(f'{label}: {a:.6f} -> {b:.6f} seconds, {a/b:.3f}x, {(b/a-1):+.2%}')
for k in ('total','load_and_broadcast_graph','mpi_reduce_results','pagerank','write_csv'):
    compare(k,med('mpi',16,k),med('hybrid',16,k))
for job in (45233,45234):
    p=root/f'results/pipeline/scitech_20261213/job_{job}_mpi'
    require('PASS: 203769 rows' in (p/'parity.txt').read_text(),p)
    a,b=[read(p/f'{k}.meta.json') for k in ('reference','features')]
    require((b['mpi_ranks'],b['omp_threads_per_rank'])==(4,4),p)
    require(all(a[k]==b[k] for k in ('n_nodes','directed_edges','pagerank_iterations','pagerank_damping')),p)
    if job==45233:
        compare('Sequential to hybrid, job 45233',a['timings_sec']['total'],b['timings_sec']['total'])
for variant in ('original','augmented'):
    p=root/'results/graph_ml/ablation_45170/runs/ablation_1_job_45170'/variant/'metrics.json'
    t=read(p)['test']
    tp,tn,fp,fn=[t[k] for k in ('tp','tn','fp','fn')]
    require(tp+fn==408 and tn+fp==8433,p)
    for k,v in zip(('precision','recall','f1'),(tp/(tp+fp),tp/(tp+fn),2*tp/(2*tp+fp+fn))):
        require(math.isclose(v,t[k]),p)
    print(f"{variant}: F1 {t['f1']:.2%}, FP {fp}, FN {fn}")

"""Rebuild the six-page technical report from this package."""
from pathlib import Path
import os, csv, subprocess, sys
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit, ImageReader
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase.pdfmetrics import stringWidth
os.chdir(Path(__file__).resolve().parents[2])
subprocess.run([sys.executable,'docs/check_results.py'],check=True)
W,H=A4
c=Canvas('docs/archive/Technical_report.pdf',pagesize=A4,invariant=1)
c.setTitle('Parallel graph extraction and illicit transaction detection | Elliptic')
ink='#102E46'; teal='#006C66'; muted='#445C70'
normal='Helvetica'; bold='Helvetica-Bold'
def line(x,y,t,z=10,f=normal,col=ink):
    assert x+stringWidth(t,f,z)<W-21,(t,x)
    c.setFillColor(HexColor(col));c.setFont(f,z);c.drawString(x,y,t)
def page(i,title,tag):
    global y
    if i>1:c.showPage()
    line(42,798,'IE UNIVERSITY     /     GROUP 7     /     ELLIPTIC',9,bold,teal)
    line(410,798,tag,9,bold,muted)
    line(42,753,title,23,bold)
    c.setStrokeColor(HexColor('#9FC5C7'));c.line(42,783,W-42,783);c.line(42,46,W-42,46)
    line(42,29,'SciTech    /    December 2026                                      github.com/Palee222/HPC',9,normal,muted)
    c.linkURL('https://github.com/Palee222/HPC',(270,22,445,41))
    line(526,29,f'{i} / 6',9,bold)
    y=723
def para(t,z=11):
    global y
    for s in simpleSplit(t,normal,z,W-84):
        line(42,y,s,z);y-=z*1.35
    y-=9
def head(t):
    global y
    y-=5;line(42,y,t,14,bold,teal);y-=21
def table(rows,widths):
    global y
    for i,r in enumerate(rows):
        if i%2==0:
            c.setFillColor(HexColor('#E6F2F1'));c.rect(42,y-5,W-84,18,fill=1,stroke=0)
        x=48
        for t,w in zip(r,widths):
            assert stringWidth(t,bold,9)<w-3,(t,w)
            line(x,y,t,9,bold if i==0 else normal);x+=w
        y-=18
    y-=10
def plot(key,x,w):
    p=next(Path('results/figures').glob('*'+key+'.png'))
    a,b=ImageReader(str(p)).getSize()
    h=w*b/a;c.drawImage(str(p),x,y-h,w,h);return h
def end():
    print('Remaining space above footer',round(y-46))
    assert y>43
page(1,'Parallel graph extraction for fraud detection','01    /    APPLICATION')
para('Can parallel graph processing preserve the sequential result while reducing runtime? Do the resulting features help a graph neural network identify illicit Bitcoin transactions? We test computation and prediction separately.')
head('1    Problem and application')
para('The Elliptic data contain 203,769 transactions and 234,355 directed edges over 49 time steps. Only 4,545 transactions are labeled illicit and 42,019 licit. The remaining 157,205 provide graph context. We exclude them from supervised scoring and report precision, recall and F1 for the illicit class.')
table([['Stage','Operation','Output'],['Prepare','Map transaction IDs in feature row order','Edges, labels and split masks'],['Extract','Run sequential C or parallel kernels','11 structural features per node'],['Validate','Compare rows, IDs, numeric values and hashes','Aligned float64 tensor'],['Train','Sample neighborhoods and fit a four-layer GCN','Two logits per seed node'],['Evaluate','Select a checkpoint and threshold on validation','Held-out confusion counts']],[75,251,185])
head('2    HPC implementation')
para('The C reference uses sorted compressed sparse row adjacency. It computes four degree measures, mean and maximum neighbor degree, two-hop reach, triangle count, clustering, component size and PageRank. A stamp array marks visited neighbors without clearing an entire array for each source.')
para('OpenMP shares graph storage. Static scheduling handles regular loops. Dynamic scheduling assigns two-hop work in chunks of eight and triangles one node at a time. Private stamp arrays avoid concurrent writes. These choices target uneven work at hubs. We did not time each choice separately.')
para('MPI rank zero broadcasts the graph. A greedy assignment distributes whole time steps using degree-squared work and PageRank costs. Edges stay within steps, so ranks can iterate locally. Rank zero combines results and writes the CSV. Hybrid execution adds OpenMP workers inside each rank. The graph still occupies memory on every rank.')
para('Slurm allocates resources through sbatch. The scripts use srun for parallel steps. GPU jobs launch one MPI process per GPU in Apptainer with CUDA access. Workers stage gradients in host memory, sum them with MPI Allreduce, average across ranks and update their local models.')
para('Implementation sources     src/reference/graph.c, src/reference/features.c, src/parallel/OpenMP.c, src/parallel/MPI.c and src/graph_ml/train.py.',9)
end()
page(2,'CPU scaling on a fixed transaction graph','02    /    PERFORMANCE')
head('3    Experimental methodology')
para('SciTech job 45267 ran on fortran, an AMD EPYC 9755 host, with GCC 12.3.0 and Open MPI runtime 4.1.5. The build used -O2, C11 and -fopenmp for parallel targets. Threads bound closely to cores. Each of 15 configurations ran three times. All 45 logs record parity on 203,769 rows with zero PageRank difference. The graph and 200 PageRank iterations stayed fixed.')
para('Program wall time includes graph setup and CSV output. It excludes queueing, compilation and the external parity check. For each mode, speedup is its one-CPU median divided by the current median. Efficiency is speedup divided by CPUs (ranks times threads). MPI uses one thread per rank. Hybrid uses two beyond its 1 x 1 baseline.',10)
head('4    Performance results')
rows=list(csv.DictReader(next(Path('results/parallel').glob('bench*/scaling.csv')).open()))
data=[['CPUs']+['OpenMP    s / x / %','MPI    s / x / %','Hybrid    s / x / %']]
for n in [1,2,4,8,16]:
    row=[str(n)]
    for m in ['openmp','mpi','hybrid']:
        r=next(r for r in rows if r['mode']==m and int(r['total_cpus'])==n)
        row.append("%.6f / %.3f / %.2f"%(float(r['median_seconds']),float(r['speedup']),100*float(r['efficiency'])))
    data.append(row)
table(data,[50,154,154,153])
h=plot('median_seconds',42,250)
h=max(h,plot('speedup',302,250))
y-=h+10
h=plot('efficiency',42,250)
for j,s in enumerate(['The lowest median was 0.279883 s','with 8 ranks and 2 threads per rank.','','OpenMP peaked at 1.596x with eight','threads. Its larger one-thread baseline','helps explain why its highest speedup','coincides with a slower absolute time.']):
    line(309,y-20-j*15,s,10,bold if j<2 else normal)
y-=h+15
para('Source     results/parallel/bench_20261213_121657/measurements.csv and scaling.csv. Plots generated by src/analysis/figures.py. The small repetition count limits precision.',9)
end()
page(3,'Where parallel execution saved time','03    /    OPTIMIZATION')
head('5    Profiling and optimization')
para('The reference and OpenMP programs use monotonic wall timers. MPI reports the maximum rank time per parallel phase. MPI uses MPI_Wtime around setup, kernels, reduction and output. These measurements identify costly phases. They cannot separate disk latency from formatting or isolate network transfer within graph setup.')
para('In job 45233 on fortran, replacing sequential traversal with MPI time-step decomposition and threaded kernels reduced program time from 0.478546 s to 0.319846 s (1.496x, 33.16% less time). Both used the same graph and 200 PageRank iterations. The comparison passed on every row. This is one observation per implementation with different CPU counts.')
head('Fixed-budget sensitivity to MPI decomposition')
para('Job 45267 also lets us compare two ways to use 16 CPUs on one host. The same MPI executable used either 16 single-threaded ranks or eight ranks with two OpenMP threads. Fewer ranks hold fewer full graph copies. The table shows medians of three trials per layout.')
table([['Program phase','16 ranks x 1','8 ranks x 2','Change'],['Load and broadcast','147.626 ms','117.882 ms','-20.1%'],['Result reduction','21.142 ms','14.529 ms','-31.3%'],['PageRank','14.647 ms','17.644 ms','+20.5%'],['CSV output','140.392 ms','121.685 ms','-13.3%'],['Whole program','330.928 ms','279.883 ms','-15.4%']],[170,119,119,103])
para('The hybrid layout saved 51.045 ms at the median even though PageRank slowed down. Setup and output each took about 0.12 s. Both remain targets for optimization. Output varied from 139.608 to 225.365 ms for pure MPI, so the full saving cannot be attributed to communication. Independently calculated stage medians need not sum to the total.')
head('6    Comparing technologies')
para('OpenMP avoids graph replication within a process. PageRank fell from 387.866 ms at one thread to 156.906 ms at eight, close to the 150.565 ms spent writing CSV. Increasing to 16 threads brought no further total-time gain. MPI supports multiple hosts. Job 45234 on fortran and haskell used two ranks per node and four threads per rank. All rows passed parity. That run demonstrates distributed execution without establishing a multi-node speedup.')
para('The team also explored CUDA through PyTorch for learning. The course CUDA image lacked Python, so the team built a separate Apptainer environment. Host-staged gradients add transfers. A GPU profiler would be needed to quantify their contribution.',10)
para('Records     results/pipeline/scitech_20261213/job_45233_mpi/ and job_45234_mpi/, sacct.txt and job 45267 raw timers under results/parallel/.',9)
end()
page(4,'Structural features changed the error mix','04    /    GPU TRAINING')
head('Paired sensitivity experiment on one GPU')
para('Job 45170 ran both models in sequence on the same NVIDIA RTX PRO 6000 Blackwell Server Edition on fortran. Each used seed 42, PyTorch 2.10.0+cu128 and Open MPI 4.1.6. The original model used 165 inputs. The second added 11 structural columns from the Role 4 sequential-reference NPZ. Parameter count rose from 19,074 to 19,778.')
table([['Chronological split','Time steps','All nodes','Labeled nodes'],['Training','1-34','136,265','29,894'],['Validation','35-41','30,680','7,829'],['Test','42-49','36,824','8,841']],[155,110,110,136])
para('Training-period statistics standardize each input before clipping to [-10, 10]. The GCN samples up to 10, 5, 5 and 5 neighbors over successive hops. Three 64-unit hidden layers use ReLU and 0.3 dropout. A fourth layer produces two logits. Adam uses a 0.001 learning rate with weighted cross-entropy and a global batch of 384 seed nodes.')
para('Validation F1 selected the checkpoint and threshold, with patience 15 and a 100-epoch cap. Both runs selected 0.70. The original selected epoch 12 of 27 and the augmented model selected 45 of 60. Each evaluated the same 408 illicit and 8,433 licit test examples.',10)
h=plot('ablation_metrics',42,250)
h=max(h,plot('ablation_confusion',302,250))
y-=h+15
para('Adding the structural features reduced false alarms from 78 to 47 and increased missed illicit transactions from 257 to 280. Precision rose from 65.94% to 73.14%, recall fell from 37.01% to 31.37% and F1 fell from 47.41% to 43.91%. One seed and a change in model width limit generalization.')
para('Separate original-feature runs used one GPU (35064), one GPU on each of two nodes (35065) and two GPUs on one node (35066). Their F1 scores were 48.68%, 47.90% and 49.19%. The trainer shuffles seeds and gives each rank an equal count. Hardware, sampled neighborhoods, local loss weighting and epoch counts differ. These runs cannot establish GPU speedup.',10)
para('Records     results/graph_ml/ablation_45170/ and evidence/runs/. The paired job took 3 min 42 s including probes and setup.',9)
end()
page(5,'How to reproduce the measurements','05    /    EVIDENCE')
head('7    Reproducibility')
para('Repository     https://github.com/Palee222/HPC',12)
c.linkURL('https://github.com/Palee222/HPC',(42,y+10,400,y+36))
para('Evidence revision     d6d82ec2773ebf5741f0b48b9c2e81e569872cf1',10)
para('The package contains the application at this revision, an updated REPRODUCE.md and a lightweight checker. Run the following in the extracted root with Python 3.11 or newer. It reads the stored measurements and confusion counts without requiring GPU access.')
def code(lines):
    global y
    for s in lines:
        line(47,y,s,9,'Courier',teal);y-=14
    y-=6
code(['python3 docs/check_results.py'])
head('Recreate the CPU experiment')
para('Obtain the three Elliptic CSVs using the mirror commands in REPRODUCE.md. Use a fresh project root on SciTech. Run each job after its predecessor succeeds. The pipeline builds the programs, verifies raw checksums, creates the canonical inputs and compares both implementations. The benchmark writes measurements.csv and scaling.csv.')
code(['source env/modules.sh','export ELLIPTIC_DATA_DIR="$PWD/elliptic_bitcoin_dataset"','sbatch --wait --partition=cpu slurm/pipeline.sbatch','sbatch --wait --partition=cpu slurm/pipeline_2nodes.sbatch','sbatch --partition=cpu slurm/benchmark.sbatch'])
head('Recreate the paired GPU experiment')
para('In a fresh shell, follow the package guide to build or select training.sif and export APPTAINER_IMAGE. The first job below builds and compares two feature files before packing the tensor. After it succeeds, load the matching MPI module and submit training with the defaults on page 4.')
code(['sbatch --wait --partition=cpu slurm/graph_ml/prepare_features.sbatch','module load OpenMPI/4.1.6-GCC-13.2.0','export SLURM_MPI_TYPE=pmix OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,vader,tcp','sbatch --partition=gpu slurm/graph_ml/submit_ablation_1.sbatch'])
head('What the evidence establishes')
para('An independent eight-thread OpenMP run under WSL2 reproduced all 203,769 rows, including identical feature CSV bytes and 52 passing contract checks. Role 6 audited the existing MPI and GPU records. The historical CPU archive lacks the original executable hashes, scheduler allocation dump and submission commit. The paired run preserves source snapshots and hashes, but its submission commit is unknown. The image and raw tensor remain external.',10)
para('See docs/analysis/claims_to_evidence.csv, results/analysis/evidence/, results/graph_ml/ and the archived audit in results/analysis/audit.json. The older Role 5 manifest verifies at its pinned revision.',9)
end()
page(6,'Scaling beyond the current graph','06    /    OUTLOOK')
head('8    EuroHPC scale-up plan')
for s in Path('docs/archive/EuroHPC.md').read_text().strip().split('\n\n')[1:]:
    if s.startswith('## '):
        y-=2;line(42,y,s[3:],11,bold);y-=16
    else:para(s,10)
head('9    Conclusions')
para('For this graph, eight ranks with two threads each gave the lowest median. Output and setup now warrant more attention than further PageRank tuning. For detection, the original inputs retained more illicit transactions at higher F1. Repeated matched seeds and larger graphs are needed before choosing a production configuration. The main lesson is to measure the full workflow and verify correctness whenever the decomposition changes.',10)
end()
c.save()

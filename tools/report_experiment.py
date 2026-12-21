"""Export small English summaries/figures from local experiment outputs."""
import argparse
import csv
import json
import os
import shutil
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR','/tmp/lsci-report-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--latency',type=Path,required=True)
    p.add_argument('--preview',type=Path,required=True)
    p.add_argument('--output',type=Path,default=Path('benchmarks/recorded/2026-12-21'))
    p.add_argument('--figures',type=Path,default=Path('docs/media'))
    a=p.parse_args();(a.output/'profiles').mkdir(parents=True,exist_ok=True);a.figures.mkdir(parents=True,exist_ok=True)
    cases=['matched-baseline','matched-optimized','optimized-spawn','load-baseline','load-optimized-spawn','load-pooled','load-pooled-single','adaptive-final']
    summaries={name:json.loads((a.latency/name/'summary.json').read_text()) for name in cases}
    rows=[]
    for name,d in summaries.items():
        shutil.copyfile(a.latency/name/'summary.json',a.output/'profiles'/f'{name}.json')
        rows.append(dict(case=name,frames=d['frames'],warmup=d['warmup'],threads=d['threads'],
                         competing_CPU_workers=d.get('competing_CPU_workers',0),preview=d['preview'],
                         median_ms=d['P50_ms'],P95_ms=d['P95_ms'],P99_ms=d['P99_ms'],max_ms=d['max_ms'],over40=d['over40']))
    with (a.output/'latency_summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
    for name in ['controlled_summary.csv','controlled_trials.csv','controlled_trace.csv','real_summary.csv','replay_resets.csv']:
        (a.output/name).write_text((a.preview/name).read_text())
    for name in ['paced-replay.json','paced-replay-ready.json']:
        shutil.copyfile(a.latency/name,a.output/name)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(11,4.4))
    for ax,names,labels in [(axes[0],['matched-baseline','matched-optimized','adaptive-final'],['v0.1.0','Optimized AS3','Experimental\nadaptive']),
                            (axes[1],['load-baseline','load-pooled'],['v0.1.0','Optimized AS3'])]:
        x=np.arange(len(names));p99=[summaries[n]['P99_ms'] for n in names];maximum=[summaries[n]['max_ms'] for n in names]
        ax.bar(x,p99,color=['#52657c','#128078','#db9637'][:len(names)],width=.58,label='P99')
        ax.scatter(x,maximum,marker='D',color='#b12c37',s=30,label='Maximum',zorder=4)
        ax.axhline(40,color='#b12c37',linestyle='--',linewidth=1,label='40 ms budget')
        ax.set_xticks(x,labels);ax.set_ylabel('Compute time (ms)');ax.set_ylim(0,max(46,max(maximum)*1.25))
        for i,n in enumerate(names):
            d=summaries[n];ax.text(i,d['max_ms']+2,f"{d['over40']}/{d['frames']} >40 ms",ha='center',fontsize=8)
        ax.grid(axis='y',alpha=.16);ax.set_axisbelow(True)
    axes[0].set_title('Ordinary replay | 1,200 measured frames')
    axes[1].set_title('Two competing CPU processes | 600 frames')
    axes[0].legend(loc='upper left',fontsize=8)
    fig.suptitle('Lower typical cost; rare stalls remain under CPU contention',fontsize=13)
    fig.tight_layout();fig.savefig(a.figures/'latency-2026-12-21.png',dpi=180);plt.close(fig)
    with (a.preview/'controlled_trace.csv').open() as f:trace=list(csv.DictReader(f))
    with (a.preview/'controlled_summary.csv').open() as f:controlled=list(csv.DictReader(f))
    fig,axes=plt.subplots(1,2,figsize=(11,4.1),gridspec_kw={'width_ratios':[1.4,1]})
    names=['instant','as3','adaptive'];colours=['#95a1ad','#db9637','#128078']
    for name,colour in zip(names,colours):
        selected=[r for r in trace if r['method']==name]
        t=[float(r['time_s']) for r in selected];y=[float(r['K']) for r in selected]
        axes[0].plot(t,y,color=colour,label=name,linewidth=1.5)
    selected=[r for r in trace if r['method']=='instant']
    axes[0].plot([float(r['time_s']) for r in selected],[float(r['truth']) for r in selected],'k--',linewidth=1.1,label='Known toy truth')
    axes[0].set(xlim=(2.8,6.2),xlabel='Time (s)',ylabel='ROI mean K',title='K-domain toy: strong pulse, step and weak pulse')
    axes[0].legend(fontsize=8);axes[0].grid(alpha=.16)
    for j,key in enumerate(['strong_one_frame_gain','weak_one_frame_gain']):
        v=[100*float(next(r for r in controlled if r['method']==n and float(r['noise_log_sigma'])==.03)[key]) for n in names]
        axes[1].bar(np.arange(3)+(j-.5)*.34,v,width=.32,label='20% K pulse' if j==0 else '3% K pulse',color='#128078' if j==0 else '#db9637')
    axes[1].set_xticks(range(3),names);axes[1].set(ylabel='Retained one-frame amplitude (%)',ylim=(0,115),title='Eight seeds | log-noise sigma 0.03')
    axes[1].legend(fontsize=8);axes[1].grid(axis='y',alpha=.16);axes[1].set_axisbelow(True)
    fig.suptitle('Experimental preview preserves strong supported events; weak events remain attenuated',fontsize=12)
    fig.tight_layout();fig.savefig(a.figures/'controlled-transient-2026-12-21.png',dpi=180);plt.close(fig)
    print('Small summaries and two scientific figures exported; no RAW or full videos.')


if __name__=='__main__':main()

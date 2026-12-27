"""Replot archived aggregates; does not access recordings or replace timings."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'outputs/motion-memory-overview.png')
    args=parser.parse_args();args.output.parent.mkdir(parents=True,exist_ok=True)
    folder=ROOT/'benchmarks/recorded/2026-12-24'
    null=pd.read_csv(folder/'CONTROLLED_NULL.csv')
    events=pd.read_csv(folder/'CONTROLLED_EVENT_SUMMARY.csv')
    coverage=pd.read_csv(folder/'TRACKING_COVERAGE_SUMMARY.csv',dtype={'recording':str})
    latency=pd.read_csv(folder/'PRELOADED_LATENCY_SUMMARY.csv',dtype={'recording':str})
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(12,8.5))
    a=null[null.motion]
    for arm,offset,color in [('fixed',-.24,'#c98633'),('tracked',0.,'#087f78'),('oracle',.24,'#9babb4')]:
        q=a[a.arm==arm]
        axes[0,0].bar(np.arange(3)+offset,100*q.null_candidate_fraction.to_numpy(),.22,color=color,label=arm)
    axes[0,0].set_xticks(range(3),['iid, 1%','AR1, 1%','AR1, 2%'])
    axes[0,0].set(ylabel='False local candidates (%)',title='Controlled constant K + image motion')
    axes[0,0].legend(fontsize=8)
    a=events[events.motion&(events.rho==0)&(events.sigma==.01)&(events.duration==2)]
    for method,offset,color in [('frac',-.17,'#087f78'),('ema',.17,'#416fa5')]:
        q=a[a.method==method].set_index('arm')
        axes[0,1].bar(np.arange(3)+offset,100*q.reindex(['fixed','tracked','oracle']).peak,.30,color=color,label=method)
    axes[0,1].axhline(100,ls='--',color='#6c7682',lw=.8)
    axes[0,1].set(xticks=range(3),xticklabels=['fixed','tracked','oracle'],ylabel='Median paired peak retention (%)',ylim=(0,120),title='Known 3% event lasting 2 frames')
    axes[0,1].legend(fontsize=8)
    axes[0,1].text(.02,.97,'Noise equality checked for tracked memory comparison',transform=axes[0,1].transAxes,va='top',fontsize=8)
    a=coverage[coverage.patch=='V2'].set_index('recording').reindex(['123545','123952','130642'])
    axes[1,0].bar(range(3),100*a.strict_fraction,color='#087f78',label='Strict local check')
    axes[1,0].bar(range(3),100*a.model_fraction,bottom=100*a.strict_fraction,color='#d18a2e',label='Rigid model only')
    axes[1,0].set(xticks=range(3),xticklabels=a.index,ylabel='Accepted source frames (%)',ylim=(0,120),title='Small-vessel candidate V2 | coverage')
    axes[1,0].legend(fontsize=8,loc='upper left')
    axes[1,0].text(.02,.02,'Model-only does not verify vessel identity',transform=axes[1,0].transAxes,fontsize=8)
    for mode,offset,color in [('research',-.17,'#8796a3'),('bounded',.17,'#087f78')]:
        a=latency[latency['mode']==mode].set_index('recording').reindex(['123545','123952','130642'])
        axes[1,1].bar(np.arange(3)+offset,a.P99_ms,.30,color=color,label=mode)
    axes[1,1].axhline(40,ls='--',color='#ad414d',label='40 ms budget')
    axes[1,1].set(xticks=range(3),xticklabels=['123545','123952','130642'],ylabel='P99 core processing (ms)',title='Preloaded RAW | 160 calls per condition')
    axes[1,1].legend(fontsize=8)
    axes[1,1].text(.02,.02,'Excludes disk, RGB/GUI, camera SDK and exposure',transform=axes[1,1].transAxes,fontsize=8)
    fig.suptitle('Anatomical tracking and K-coordinate compensation | recorded 2026-12-24',fontsize=14)
    fig.tight_layout();fig.savefig(args.output,dpi=180);plt.close(fig)
    print(f'Saved aggregate-only figure: {args.output.name}')


if __name__=='__main__':main()

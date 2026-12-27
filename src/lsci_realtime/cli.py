"""Build, synthetic smoke test, and compute/file replay benchmark."""
from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .native import build_native
from .pipeline import Config, Pipeline


def benchmark(args):
    if args.frames < 1 or args.warmup < 0 or args.fps <= 0:
        raise ValueError("Positive frames/fps and nonnegative warmup required.")
    with ExitStack() as stack:
        tif = None
        if args.tiff:
            try:
                import tifffile
            except ImportError as exc:
                raise RuntimeError("Install the tiff extra: pip install '.[tiff]'.") from exc
            tif = stack.enter_context(tifffile.TiffFile(args.tiff))
            if args.start < 0 or args.start+args.frames+args.warmup > len(tif.pages):
                raise ValueError("Requested frame range is outside the TIFF.")
            shape = tuple(tif.pages[args.start].shape)
            synthetic = None
        else:
            shape = (args.height,args.width)
            rng = np.random.default_rng(20261216)
            synthetic = np.clip(rng.normal(1200,60,shape),1,4094).astype(np.uint16)
        cv2.setNumThreads(2)
        pipeline = stack.enter_context(Pipeline(shape,Config(
            fps=args.fps,threads=args.threads,preview=args.preview,native_backend=args.backend)))
        rows = []
        for i in range(args.warmup+args.frames):
            t0 = perf_counter()
            raw = tif.pages[args.start+i].asarray() if tif else synthetic
            t1 = perf_counter()
            result = pipeline.process(raw,i/args.fps,i)
            t2 = perf_counter()
            if i>=args.warmup:
                rows.append(dict(frame=i,read_ms=1000*(t1-t0),compute_ms=1000*(t2-t1),
                                 read_to_rgb_ms=1000*(t2-t0),qc_flags=";".join(result.quality.flags)))
        times = np.array([r['compute_ms'] for r in rows])
        summary = dict(source="local TIFF" if tif else "synthetic compute-only input; not physiology",
                       shape=list(shape),output_shape=list(result.k_current.shape),frames=args.frames,
                       warmup=args.warmup,threads=args.threads,preview=args.preview,native_backend=args.backend,
                       frame_budget_ms=1000/args.fps,median_compute_ms=float(np.median(times)),
                       P95_compute_ms=float(np.percentile(times,95)),P99_compute_ms=float(np.percentile(times,99)),
                       over_budget_fraction=float(np.mean(times>1000/args.fps)),
                       P95_read_to_rgb_ms=float(np.percentile([r['read_to_rgb_ms'] for r in rows],95)),
                       python=sys.version.split()[0],platform=platform.platform(),
                       numpy=np.__version__,opencv=cv2.__version__,
                       scope="Includes spatial K, QC, current/preview indices and RGB. Excludes SDK, GUI, input-slot copy, recording and exposure.")
        target=Path(args.output);target.mkdir(parents=True,exist_ok=True)
        (target/'summary.json').write_text(json.dumps(summary,indent=2))
        with (target/'frames.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
        if args.command=='demo':
            cv2.imwrite(str(target/'synthetic-preview.png'),cv2.cvtColor(result.rgb,cv2.COLOR_RGB2BGR))
        print(json.dumps(summary,indent=2))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    build=sub.add_parser('build',help='Compile the native C++17 operator.')
    build.add_argument('--directory',type=Path)
    for name in ['benchmark','demo']:
        p=sub.add_parser(name,help='Benchmark local TIFF or synthetic input; data stay local.')
        p.add_argument('--height',type=int,default=2048)
        p.add_argument('--width',type=int,default=2048)
        p.add_argument('--frames',type=int,default=120 if name=='benchmark' else 12)
        p.add_argument('--warmup',type=int,default=20 if name=='benchmark' else 3)
        p.add_argument('--fps',type=float,default=25.)
        p.add_argument('--threads',type=int,choices=[1,2,4],default=2)
        p.add_argument('--preview',choices=['as3','instant','adaptive'],default='as3')
        p.add_argument('--backend',choices=['pooled','spawn'],default='pooled')
        p.add_argument('--tiff',type=Path)
        p.add_argument('--start',type=int,default=0)
        p.add_argument('--output',type=Path,default=Path('outputs')/name)
    args=parser.parse_args(argv)
    if args.command=='build':print(build_native(args.directory))
    else:benchmark(args)

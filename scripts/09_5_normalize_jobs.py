#!/usr/bin/env python3
"""Normalizza i posti di lavoro delle zone adattive al totale stabile di progetto."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import geopandas as gpd
import numpy as np


def largest_remainder(weights, total):
    w=np.asarray(weights,dtype=float)
    if total<=0 or w.sum()<=0: return np.zeros(len(w),dtype=np.int64)
    exact=w/w.sum()*total
    base=np.floor(exact).astype(np.int64)
    rem=int(total-base.sum())
    if rem>0: base[np.argsort(-(exact-base),kind='stable')[:rem]]+=1
    return base

p=argparse.ArgumentParser()
p.add_argument('--zones',type=Path,required=True)
p.add_argument('--config',type=Path,default=Path('config/city-model.json'))
p.add_argument('--target',type=int)
a=p.parse_args()
cfg=json.loads(a.config.read_text(encoding='utf-8'))
target=a.target or int(cfg.get('adaptive_grid',{}).get('target_total_jobs',552705))
z=gpd.read_parquet(a.zones)
old=int(z.jobs.sum())
z['jobs_raw_before_normalization']=z.jobs.astype(int)
z['jobs']=largest_remainder(z.jobs.to_numpy(dtype=float),target)
z['attractiveness']=(z.jobs + z.get('poi_attraction',0)).round(2)
z.to_parquet(a.zones,index=False)
print(json.dumps({'old_jobs':old,'target_jobs':target,'new_jobs':int(z.jobs.sum()),'zones_changed':int((z.jobs!=z.jobs_raw_before_normalization).sum())},indent=2))

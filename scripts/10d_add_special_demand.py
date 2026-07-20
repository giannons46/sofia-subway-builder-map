#!/usr/bin/env python3
from __future__ import annotations
import argparse, gzip, json, math
from pathlib import Path
import numpy as np
import geopandas as gpd
from shapely.geometry import Point


def largest_remainder(weights, total):
    w=np.asarray(weights,dtype=float)
    if total<=0 or w.sum()<=0:return np.zeros(len(w),dtype=np.int64)
    exact=w/w.sum()*total; base=np.floor(exact).astype(np.int64)
    rem=int(total-base.sum())
    if rem>0: base[np.argsort(-(exact-base),kind='stable')[:rem]]+=1
    return base


def load_json_gz(path):
    with gzip.open(path,'rt',encoding='utf-8') as f:return json.load(f)


def save_json_gz(path,obj):
    with gzip.open(path,'wt',encoding='utf-8') as f:json.dump(obj,f,separators=(',',':'),ensure_ascii=False)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--base-demand',required=True)
    ap.add_argument('--zones',required=True)
    ap.add_argument('--skims',required=True)
    ap.add_argument('--output',required=True)
    ap.add_argument('--report',required=True)
    ap.add_argument('--config',required=True)
    args=ap.parse_args()

    d=load_json_gz(args.base_demand)
    zones=gpd.read_parquet(args.zones)
    zones=zones[(zones['population']>0)|(zones['jobs']>0)].reset_index(drop=True)
    sk=np.load(args.skims); time_skim=sk['time_skim']; dist_skim=sk['dist_skim']
    ids=[p['id'] for p in d['points']]
    if len(zones)!=len(ids):raise RuntimeError('Zone e punti non allineati')
    cfg=json.loads(Path(args.config).read_text(encoding='utf-8'))

    # Trova il punto di domanda più vicino a ogni attrattore.
    zproj=zones.to_crs(32634)
    cent=zproj.geometry.centroid
    attractions=[]
    for a in cfg['attractions']:
        pt=gpd.GeoSeries([Point(a['lon'],a['lat'])],crs=4326).to_crs(32634).iloc[0]
        j=int(np.argmin(cent.distance(pt).to_numpy()))
        attractions.append({**a,'zone_index':j,'point_id':ids[j],
                            'distance_to_point_m':round(float(cent.iloc[j].distance(pt)),1)})

    # Quote da riallocare, non nuova popolazione.
    cat_cfg=cfg['category_reallocation']
    source_groups={'students':[],'other_urban':[]}
    preserved=[]
    for p in d['pops']:
        pid=p['id']
        if pid.startswith('sof_stu_'): source_groups['students'].append(p)
        elif pid.startswith('sof_urb_'): source_groups['other_urban'].append(p)
        else: preserved.append(p)

    attr_by_source={k:[a for a in attractions if a['source_category']==k] for k in source_groups}
    output=list(preserved)
    counter=0
    stats={}

    for source,groups in source_groups.items():
        total=sum(int(g['size']) for g in groups)
        share=float(cat_cfg[source]['share'])
        target_total=int(round(total*share))
        attrs=attr_by_source[source]
        attr_alloc=largest_remainder([a['weight'] for a in attrs],target_total)
        remaining_attr=attr_alloc.copy()
        moved=0; kept=0; new_special_groups=0; split_groups=0

        # Ripartizione proporzionale per gruppo, così tutte le origini contribuiscono.
        group_move=largest_remainder([int(g['size']) for g in groups],target_total)
        for g,move_size in zip(groups,group_move):
            size=int(g['size']); move_size=min(int(move_size),size); keep=size-move_size
            if keep>0:
                q=dict(g); q['size']=keep; output.append(q); kept+=keep
            if move_size<=0:continue
            if keep>0: split_groups+=1
            # Distribuisce il blocco tra gli attrattori con capacità residua.
            alloc=largest_remainder(remaining_attr,move_size)
            # Evita superamenti dovuti all'ultima riga.
            alloc=np.minimum(alloc,remaining_attr)
            deficit=move_size-int(alloc.sum())
            if deficit>0:
                room=remaining_attr-alloc
                alloc+=largest_remainder(room,deficit)
                alloc=np.minimum(alloc,remaining_attr)
            i=ids.index(g['residenceId'])
            for a,n in zip(attrs,alloc):
                n=int(n)
                if n<=0:continue
                j=a['zone_index']; counter+=1
                sec=300 if i==j else int(round(time_skim[i,j])); dist=500 if i==j else int(round(dist_skim[i,j]))
                output.append({'id':f'sof_spc_{counter:07d}','size':n,'residenceId':ids[i],
                               'jobId':ids[j],'drivingSeconds':sec,'drivingDistance':dist})
                remaining_attr[attrs.index(a)]-=n; moved+=n; new_special_groups+=1
        if int(remaining_attr.sum())!=0:raise RuntimeError(f'Allocazione speciale incompleta per {source}: {remaining_attr.sum()}')
        stats[source]={'source_total':total,'reallocated':moved,'preserved':kept,
                       'share':round(moved/total,6),'new_special_groups':new_special_groups,
                       'split_source_groups':split_groups}

    # Ricostruisce popIds per origine.
    pop_ids={x:[] for x in ids}
    for p in output:pop_ids[p['residenceId']].append(p['id'])
    points=[]
    for p in d['points']:
        q=dict(p); q['popIds']=pop_ids[p['id']]; points.append(q)
    out={'points':points,'pops':output}
    before=sum(int(x['size']) for x in d['pops']); after=sum(int(x['size']) for x in output)
    if before!=after:raise RuntimeError(f'Popolazione cambiata: {before} -> {after}')
    save_json_gz(args.output,out)

    for a,n in zip(attractions, [None]*len(attractions)):
        pass
    # Calcola persone finali per attrattore dai gruppi speciali.
    totals_by_point={a['point_id']:0 for a in attractions}
    for p in output:
        if p['id'].startswith('sof_spc_') and p['jobId'] in totals_by_point:
            totals_by_point[p['jobId']]+=int(p['size'])
    report={'population_total':after,'population_unchanged':before==after,
            'worker_groups_unchanged':len(preserved),'categories':stats,
            'attractions':[{**a,'allocated_people':totals_by_point[a['point_id']]} for a in attractions],
            'assumptions':cfg['notes']}
    Path(args.report).write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(report,indent=2,ensure_ascii=False))

if __name__=='__main__':main()

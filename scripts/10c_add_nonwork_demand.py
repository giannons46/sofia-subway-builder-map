#!/usr/bin/env python3
from __future__ import annotations
import argparse, gzip, json, math
from pathlib import Path
import numpy as np
import geopandas as gpd


def largest_remainder(weights, total):
    w=np.asarray(weights,dtype=float)
    if total<=0 or w.sum()<=0:return np.zeros(len(w),dtype=np.int64)
    exact=w/w.sum()*total; base=np.floor(exact).astype(np.int64)
    rem=int(total-base.sum())
    if rem>0: base[np.argsort(-(exact-base),kind='stable')[:rem]]+=1
    return base


def alloc_row(total, weights, self_idx=None, self_share=0.0, max_dest=20):
    n=len(weights); out=np.zeros(n,dtype=np.int64)
    if total<=0:return out
    local=0
    if self_idx is not None and self_share>0:
        local=int(round(total*self_share)); local=min(local,total); out[self_idx]+=local
    remaining=total-local
    if remaining<=0:return out
    w=np.asarray(weights,dtype=float).copy()
    if self_idx is not None: w[self_idx]=0
    positive=np.flatnonzero(w>0)
    if len(positive)==0:
        out[self_idx if self_idx is not None else 0]+=remaining; return out
    top=positive[np.argsort(-w[positive],kind='stable')[:max_dest]]
    out[top]+=largest_remainder(w[top],remaining)
    return out


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--base-demand',required=True)
    ap.add_argument('--zones',required=True)
    ap.add_argument('--skims',required=True)
    ap.add_argument('--output',required=True)
    ap.add_argument('--report',required=True)
    ap.add_argument('--student-share',type=float,default=0.20)
    ap.add_argument('--student-local-share',type=float,default=0.15)
    ap.add_argument('--other-local-share',type=float,default=0.28)
    ap.add_argument('--minimum-nonlocal-distance-m',type=float,default=800.0)
    ap.add_argument('--short-trip-penalty-under-m',type=float,default=1200.0)
    ap.add_argument('--short-trip-weight',type=float,default=0.35)
    args=ap.parse_args()

    with gzip.open(args.base_demand,'rt',encoding='utf-8') as f:d=json.load(f)
    zones=gpd.read_parquet(args.zones)
    zones=zones[(zones['population']>0)|(zones['jobs']>0)].reset_index(drop=True)
    sk=np.load(args.skims)
    time_skim=sk['time_skim']; dist_skim=sk['dist_skim']
    if len(zones)!=len(d['points']) or time_skim.shape!=(len(zones),len(zones)):
        raise RuntimeError('Zone, punti e skim non allineati')

    ids=[p['id'] for p in d['points']]; idx={x:i for i,x in enumerate(ids)}
    worker_by_origin=np.zeros(len(ids),dtype=np.int64)
    for p in d['pops']: worker_by_origin[idx[p['residenceId']]]+=int(p['size'])
    residents=np.array([int(p['residents']) for p in d['points']],dtype=np.int64)
    residual=residents-worker_by_origin
    if np.any(residual<0): raise RuntimeError('Lavoratori superiori ai residenti in almeno una zona')

    target_students=int(round(residents.sum()*args.student_share))
    target_students=min(target_students,int(residual.sum()))
    origin_student_weight=(zones['age_lt15'].to_numpy(float)+0.08*zones['age_15_64'].to_numpy(float))
    student_orig=largest_remainder(origin_student_weight* (residual>0),target_students)
    # rispetta capacità residua per origine, redistribuendo eventuale eccedenza
    for _ in range(10):
        excess=np.maximum(student_orig-residual,0); ex=int(excess.sum())
        if ex==0: break
        student_orig=np.minimum(student_orig,residual)
        room=residual-student_orig
        student_orig+=largest_remainder(origin_student_weight*(room>0),ex)
    student_orig=np.minimum(student_orig,residual)
    # correzione finale esatta
    diff=target_students-int(student_orig.sum())
    if diff>0:
        room=residual-student_orig
        student_orig+=largest_remainder(origin_student_weight*(room>0),diff)
        student_orig=np.minimum(student_orig,residual)
    other_orig=residual-student_orig

    # Attrattività destinazioni. La capacità studenti deriva da edifici scolastici,
    # con un piccolo fondo uniforme per evitare zone isolate.
    student_dest=zones['students'].to_numpy(float)+1.5*np.sqrt(np.maximum(zones['poi_attraction'].to_numpy(float),0))+0.1
    other_dest=zones['poi_attraction'].to_numpy(float)+0.15*zones['jobs'].to_numpy(float)+0.05*zones['population'].to_numpy(float)+0.1
    finite=np.isfinite(time_skim)
    beta_student=0.045; beta_other=0.065

    new_pops=list(d['pops'])
    pop_ids_by_point={p['id']:list(p.get('popIds',[])) for p in d['points']}
    counter=len(new_pops)
    category_totals={'workers':int(worker_by_origin.sum()),'students':0,'other_urban':0}
    category_groups={'workers':len(new_pops),'students':0,'other_urban':0}

    for cat,origins,dest_base,beta,local_share,prefix in [
        ('students',student_orig,student_dest,beta_student,args.student_local_share,'sof_stu_'),
        ('other_urban',other_orig,other_dest,beta_other,args.other_local_share,'sof_urb_')]:
        for i,total in enumerate(origins):
            total=int(total)
            if total<=0: continue
            minutes=time_skim[i]/60.0
            weights=dest_base*np.exp(-beta*np.where(np.isfinite(minutes),minutes,1e9))
            weights[~finite[i]]=0
            # Con la griglia adattiva molte destinazioni ricadono a poche centinaia di metri.
            # Escludiamo i viaggi non locali sotto la soglia minima e penalizziamo
            # quelli brevi, mantenendo separata la quota locale esplicita.
            row_dist=dist_skim[i]
            nonself=np.arange(len(ids))!=i
            weights[nonself & (row_dist < args.minimum_nonlocal_distance_m)]=0
            short_mask=nonself & (row_dist >= args.minimum_nonlocal_distance_m) & (row_dist < args.short_trip_penalty_under_m)
            weights[short_mask]*=args.short_trip_weight
            alloc=alloc_row(total,weights,self_idx=i,self_share=local_share,max_dest=20)
            for j,size in enumerate(alloc):
                if size<=0: continue
                counter+=1
                pid=f'{prefix}{counter:07d}'
                sec=300 if i==j else int(round(time_skim[i,j]))
                dist=500 if i==j else int(round(dist_skim[i,j]))
                new_pops.append({'id':pid,'size':int(size),'residenceId':ids[i],'jobId':ids[j],
                                 'drivingSeconds':sec,'drivingDistance':dist})
                pop_ids_by_point[ids[i]].append(pid)
                category_totals[cat]+=int(size); category_groups[cat]+=1

    out_points=[]
    for p in d['points']:
        q=dict(p); q['popIds']=pop_ids_by_point[p['id']]; out_points.append(q)
    out={'points':out_points,'pops':new_pops}
    total_pops=sum(int(x['size']) for x in new_pops)
    if total_pops!=int(residents.sum()):
        raise RuntimeError(f'Totale pops {total_pops} != residenti {residents.sum()}')
    op=Path(args.output); op.parent.mkdir(parents=True,exist_ok=True)
    with gzip.open(op,'wt',encoding='utf-8') as f: json.dump(out,f,separators=(',',':'),ensure_ascii=False)
    report={
      'population_total':int(residents.sum()),
      'worker_population':category_totals['workers'],
      'student_population':category_totals['students'],
      'other_urban_population':category_totals['other_urban'],
      'shares':{k:round(v/int(residents.sum()),6) for k,v in category_totals.items()},
      'groups':category_groups,
      'assumptions':{
        'student_share_of_total':args.student_share,
        'student_local_share':args.student_local_share,
        'other_local_share':args.other_local_share,
        'minimum_nonlocal_distance_m':args.minimum_nonlocal_distance_m,
        'short_trip_penalty_under_m':args.short_trip_penalty_under_m,
        'short_trip_weight':args.short_trip_weight,
        'workers_preserved_from_v0.4.3':True,
        'job_counts_unchanged':True
      }
    }
    Path(args.report).write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(report,indent=2,ensure_ascii=False))

if __name__=='__main__': main()

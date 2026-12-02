"""Train-side selection of compact learned shape codes, freeze, reconstruct tests.

This trains codebook parameters, not an SFT predictor. Identity metadata is exact
and counted. There is no ESC/raw-weight fallback or per-row variable precision.
"""
import os
for _name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[_name]='1'
import argparse,collections,hashlib,json,math,time,shutil,datetime
from pathlib import Path
import numpy as np
from shape_rvq import train_rvq,encode_shapes,decode_shapes
from joint_codec import JointCodec,metadata_fields,permutation_count

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()

def write(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    p=path.with_suffix(path.suffix+'.tmp');p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n');p.replace(path)

def now():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()

def load(path):
    with Path(path).open() as f:return [json.loads(line) for line in f if line.strip()]

def shape_samples(s,n,seed):
    rng=np.random.default_rng(seed);out=[]
    for j in range(n):
        if s==1:w=np.ones(1)
        elif j%8==6:
            w=np.exp(rng.uniform(-24,0,s));w/=w.sum()
        elif j%8==7:
            w=np.ones(s);w*=np.exp(rng.normal(0,.05,s));w/=w.sum()
        else:
            alpha=[.2,.5,1.,2.,5.,10.][j%8];w=rng.dirichlet(np.full(s,alpha))
        w=np.maximum(w,1e-12);w/=w.sum();out.append(np.sort(w)[::-1])
    return np.stack(out)

def synthetic_rows(s,n,seed,prefix):
    shapes=shape_samples(s,n,seed);rng=np.random.default_rng(seed+100000)
    rows=[]
    for j,shape in enumerate(shapes):
        k=int(rng.integers(s-1,20));order=rng.choice(k+1,s,replace=False);w=np.zeros(k+1);w[order]=shape
        rows.append({'sample_id':f'{prefix}:{s}:{j}','source':prefix,'pool_size':k,'weights':w.tolist(),'split':'audit','fit_allowed':False})
    return rows

def metrics(rows,tokens,pred,codec=None):
    n=len(rows);ks=np.array([r['pool_size'] for r in rows]);sources=np.array([r['source'] for r in rows])
    ss=np.array([sum(v>0 for v in r['weights']) for r in rows]);l1=[];mx=[];exact=[];valid=[]
    for r,w in zip(rows,pred):
        a=np.asarray(r['weights']);delta=np.abs(w-a);l1.append(delta.sum());mx.append(delta.max())
        exact.append(np.array_equal(a>0,w>0));valid.append(np.isfinite(w).all() and (w>=0).all() and abs(w.sum()-1)<1e-10)
    l1=np.array(l1);mx=np.array(mx);exact=np.array(exact);valid=np.array(valid)
    groups=[('all','all',np.ones(n,dtype=bool))]
    groups += [('source',str(x),sources==x) for x in sorted(set(sources))]
    groups += [('pool_size',str(x),ks==x) for x in sorted(set(ks))]
    groups += [('support_size',str(x),ss==x) for x in sorted(set(ss))]
    report=[]
    for dim,key,take in groups:
        a={'dimension':dim,'group':key,'rows_total':int(take.sum()),'encoded_rows':int(take.sum()),'encoding_success_rate':1.,
           'support_exact_rate_all_rows':float(exact[take].mean()),'numeric_violations':int((~valid[take]).sum()),
           'l1_mean_success':float(l1[take].mean()),'l1_p95_success':float(np.quantile(l1[take],.95)),
           'max_coordinate_error_p95_success':float(np.quantile(mx[take],.95)),
           'l1_max':float(l1[take].max()),'max_coordinate_error_max':float(mx[take].max()),
           'all_sample_thresholds_fraction':float((exact[take]&valid[take]&(l1[take]<=.03)&(mx[take]<=.01)).mean())}
        a['passed']=a['support_exact_rate_all_rows']==1 and a['numeric_violations']==0 and a['l1_p95_success']<=.03 and a['max_coordinate_error_p95_success']<=.01
        report.append(a)
    result={'rows':n,'passed':all(a['passed'] for a in report),'groups':report}
    if codec is not None:
        lengths=np.array([len(t) for t in tokens]);bits=np.array([codec.bits(int(k),int(s)) for k,s in zip(ks,ss)])
        result['capacity_observed']={'fields_mean':float(lengths.mean()),'fields_p95':float(np.quantile(lengths,.95)),'fields_max':int(lengths.max()),
            'effective_fixed_width_bits_mean':float(bits.mean()),'effective_fixed_width_bits_p95':float(np.quantile(bits,.95)),
            'effective_fixed_width_bits_max':int(bits.max()),'max_field_classes':65536,'count_field_classes_max':20,'shape_field_classes':256}
        entropy=0.;code_count=0
        for k in set(ks):
            ids=np.flatnonzero(ks==k);c=collections.Counter(tuple(tokens[i]) for i in ids);p=np.array(list(c.values()))/len(ids)
            entropy+=len(ids)/n*float(-(p*np.log2(p)).sum());code_count+=len(c)
        result['empirical_H_code_given_K_bits']=entropy;result['observed_codes_counted_separately_by_K']=code_count
        result['capacity_by_support_size']=[{'s':int(s),'rows':int((ss==s).sum()),'mean_bits':float(bits[ss==s].mean()),'max_bits':int(bits[ss==s].max()),'max_fields':int(lengths[ss==s].max())} for s in sorted(set(ss))]
    return result

def shape_metrics(x,y):
    delta=np.abs(x-y)
    return {'l1_p95':float(np.quantile(delta.sum(1),.95)),'max_coordinate_p95':float(np.quantile(delta.max(1),.95)),
        'l1_mean':float(delta.sum(1).mean())}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--train-aug',type=int,default=8192);ap.add_argument('--cal-aug',type=int,default=1024)
    ap.add_argument('--iterations',type=int,default=16);ap.add_argument('--max-stages',type=int,default=8)
    args=ap.parse_args();out=args.out
    if out.exists() and any(out.iterdir()):raise ValueError('NEW_OUTPUT_REQUIRED')
    out.mkdir(parents=True);start=time.monotonic()
    def status(state,**v):write(out/'status.json',{'state':state,'updated':now(),'seconds':time.monotonic()-start,**v});print(state,v,flush=True)
    manifest=json.loads((args.data/'data_manifest.json').read_text())
    def checked(name):
        if sha(args.data/name)!=manifest['files'][name]:raise ValueError('DATA_HASH_MISMATCH '+name)
        return load(args.data/name)
    protocol={'scope':'Tokenizer reconstruction only','seed':2026111207,'train_aug_per_s':args.train_aug,'cal_aug_per_s':args.cal_aug,
        'transforms':['identity','sqrt'],'entries_per_stage':256,'max_stages':args.max_stages,'lloyd_iterations':args.iterations,
        'stages_candidates':list(range(1,args.max_stages+1)),'shape_support_sizes':list(range(1,21)),
        'selection':'per s fewest stages satisfying ALL training-side K/source groups with 20% error margin; ties smaller worst normalized error',
        'selection_margin_thresholds':{'l1_p95':.024,'max_coordinate_p95':.008},
        'formal_thresholds':{'support_exact':1.,'l1_p95':.03,'max_coordinate_p95':.01,'numeric_violations':0},
        'identity_metadata':'s and ordered-subset rank in radix65536, fully counted','no_escape_or_raw_weight_fallback':True,
        'fitting':'original fit-side rows plus new synthetic shape draws, equal 50% mass within each s for original and augmented',
        'calibration_note':'2050 original real/initial rows duplicate fit-side examples; existing/new synthetic calibration weights are independent',
        'evaluation_note':'October/old stress previously inspected in research, not a pristine blind test; fresh synthetic seed reserved until freeze',
        'cpu_threads':1,'active_models_unchanged':True,'source_sha':{p.name:sha(p) for p in Path(__file__).parent.glob('*.py')},
        'fit_sha':manifest['files']['fit_train.jsonl'],'calibration_sha':manifest['files']['calibration_fit_side.jsonl']}
    write(out/'protocol.json',protocol);status('loading_train_side')
    fit=checked('fit_train.jsonl');cal=checked('calibration_fit_side.jsonl')
    for r in fit:
        if r['split']!='train' or r.get('fit_allowed') is not True:raise ValueError('NOT_TRAIN')
        if r['source']!='synthetic_local_shape' and not '2026-08-01'<=r['date']<='2026-09-30':raise ValueError('FIT_DATE_LEAK')
    by_s=collections.defaultdict(list)
    for r in fit:by_s[sum(w>0 for w in r['weights'])].append(r)
    for s in range(1,21):cal.extend(synthetic_rows(s,args.cal_aug,2026111210+s,'new_fit_side_calibration'))
    selected={1:{'stages':0,'transform':'identity','calibration_margin_passed':True,'codebook_file':None}}
    selection_rows=[];books={};all_cal=[]
    for s in range(2,21):
        records=by_s[s];x=np.stack([np.sort(np.array(r['weights'])[np.array(r['weights'])>0])[::-1] for r in records])
        mass=np.array([r['sample_weight'] for r in records]);mass=mass/mass.sum()*.5
        aug=shape_samples(s,args.train_aug,2026111207+s);x=np.concatenate([x,aug]);mass=np.r_[mass,np.full(len(aug),.5/len(aug))]
        subset=[r for r in cal if sum(v>0 for v in r['weights'])==s]
        cx=np.stack([np.sort(np.array(r['weights'])[np.array(r['weights'])>0])[::-1] for r in subset])
        variants=[]
        for transform in ['identity','sqrt']:
            folder=out/'trained_codebooks';folder.mkdir(exist_ok=True)
            status('training_codebooks',s=s,transform=transform,training_rows=len(x))
            cb,trace=train_rvq(x,mass,entries=256,stages=args.max_stages,iterations=args.iterations,seed=2026111207+s,transform=transform)
            filename=f'trained_codebooks/s{s:02d}_{transform}.npy';np.save(out/filename,cb,allow_pickle=False)
            write(out/f'trained_codebooks/s{s:02d}_{transform}_trace.json',trace)
            allcodes=encode_shapes(cx,cb,transform=transform)
            for stages in range(1,args.max_stages+1):
                y=decode_shapes(allcodes[:,:stages],cb[:stages],transform=transform)
                # Shape order has no identity information; compare equivalent sorted originals.
                deltas=np.abs(y-cx);check_masks=[np.ones(len(subset),dtype=bool)]
                sources=np.array([r['source'] for r in subset]);ks=np.array([r['pool_size'] for r in subset])
                check_masks += [sources==v for v in set(sources)]+[ks==v for v in set(ks)]
                worst_l1=max(float(np.quantile(deltas[m].sum(1),.95)) for m in check_masks)
                worst_coord=max(float(np.quantile(deltas[m].max(1),.95)) for m in check_masks)
                v={'s':s,'transform':transform,'stages':stages,'codebook_file':filename,
                    'calibration_margin_passed':worst_l1<=.024 and worst_coord<=.008,
                    'worst_group_l1_p95':worst_l1,'worst_group_coordinate_p95':worst_coord,**shape_metrics(cx,y)}
                variants.append(v);selection_rows.append(v)
        passing=[v for v in variants if v['calibration_margin_passed']]
        if passing:choice=min(passing,key=lambda v:(v['stages'],max(v['worst_group_l1_p95']/.024,v['worst_group_coordinate_p95']/.008)))
        else:choice=min(variants,key=lambda v:max(v['worst_group_l1_p95']/.024,v['worst_group_coordinate_p95']/.008))
        selected[s]=choice;books[s]=np.load(out/choice['codebook_file'])[:choice['stages']]
        write(out/'selection_progress.json',{'by_s':selected});write(out/'rate_distortion_calibration.json',selection_rows)
        status('s_completed',**choice)
    write(out/'selection.json',{'by_s':selected,'frozen_at':now(),'test_opened':False})
    codec=JointCodec.load(out)
    tokens,pred=codec.roundtrip_many(cal);m=metrics(cal,tokens,pred,codec);write(out/'calibration_metrics.json',m)
    model_hashes={v['codebook_file']:sha(out/v['codebook_file']) for v in selected.values() if v['codebook_file']}
    model_hashes['selection.json']=sha(out/'selection.json')
    write(out/'frozen.json',{'model_hashes':model_hashes,'calibration_passed':m['passed'],
          'all_selection_margins_passed':all(v['calibration_margin_passed'] for v in selected.values()),'test_opened':False,'frozen_at':now()})
    summaries={'calibration':{'passed':m['passed'],'all':m['groups'][0],'capacity':m['capacity_observed']}}
    del fit,cal
    for filename in ['test_real_october.jsonl','support_stress.jsonl','legacy_train_audit.jsonl','legacy_test_audit.jsonl','fresh_stress']:
        status('frozen_reconstruction_test',file=filename)
        rows=checked(filename) if filename!='fresh_stress' else [r for s in range(1,21) for r in synthetic_rows(s,1024,2026111290+s,'new_frozen_stress')]
        tokens,pred=codec.roundtrip_many(rows);m=metrics(rows,tokens,pred,codec)
        name=Path(filename).stem;write(out/f'{name}_metrics.json',m)
        summaries[name]={'passed':m['passed'],'all':m['groups'][0],'capacity':m['capacity_observed']}
        if filename in ['test_real_october.jsonl','support_stress.jsonl','fresh_stress']:
            with (out/f'{name}_decoded.jsonl').open('w') as stream:
                for r,t,w in zip(rows,tokens,pred):stream.write(json.dumps({'sample_id':r['sample_id'],'pool_size':r['pool_size'],'token':t,'original':r['weights'],'decoded':w.tolist()},ensure_ascii=False)+'\n')
        write(out/'evaluation_progress.json',summaries)
        del rows,tokens,pred
    for name,digest in model_hashes.items():
        if sha(out/name)!=digest:raise ValueError('FROZEN_MODEL_MUTATED')
    capacity=[]
    for k in range(20):
        count=sum(permutation_count(k+1,s)*256**selected[s]['stages'] for s in range(1,k+2))
        capacity.append({'K':k,'valid_joint_code_space':str(count),'log2_valid_space':math.log2(count),
           'max_fields':max(1+metadata_fields(k+1,s)+selected[s]['stages'] for s in range(1,k+2)),
           'max_effective_bits':max(codec.bits(k,s) for s in range(1,k+2))})
    write(out/'capacity.json',capacity)
    accepted=all(v['passed'] for v in summaries.values())
    result={'state':'RECONSTRUCTION_ACCEPTED' if accepted else 'NOT_ACCEPTED','accepted':accepted,
        'finished':now(),'seconds':time.monotonic()-start,'summary':summaries,'next_portfolio_prediction_trained':False,
        'hybrid_learned_not_fully_neural':True,'no_fallback':True,'selected_by_s':selected,'capacity':capacity}
    write(out/'final_result.json',result);status(result['state'])

if __name__=='__main__':main()

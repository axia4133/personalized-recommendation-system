"""Train two-tower models and evaluate DEVELOPMENT VALIDATION ONLY.

There is deliberately no test phase or arbitrary evaluation split. The observed
2021 benchmark is not a fresh holdout; calendar 2022 is reserved, not read here.
"""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import psycopg
from psycopg import sql
import torch

from src.evaluation import run_baselines as baseline
from src.evaluation.metrics import binary_metrics_at_k, evaluate_rankings
from src.models.baselines import FittedMF, ItemCosine, lookup_ids, top_k
from src.models.two_tower import (FeatureRows,FittedTwoTower,USER_FEATURES,ITEM_FEATURES,
                                  train_epochs,embedding_indices)

ROOT=Path(__file__).resolve().parents[2]
SQL_DIR=ROOT/'sql/two_tower'


def validate_config(config):
    from src.data.build_temporal_datasets import validate_schema,utc_epoch
    validate_schema(config['dataset_schema'])
    if config['evaluation_policy']!='development_validation_only' or config['evaluation_split']!='validation':
        raise ValueError('Milestone 7 permits development validation only, never a test split')
    if config['genre_metadata_policy']!='static_unversioned_assumption':
        raise ValueError('Unversioned genre metadata needs the explicit assumption')
    if config['ks']!=[10,20] or config['selection_metric']!='ndcg@20':
        raise ValueError('Use the frozen K and selection metric')
    positive=['id_embedding_dimensions','hidden_dimensions','epochs','batch_size','encoding_batch_size',
              'evaluation_batch_size','torch_threads']
    for key in positive:
        if type(config[key]) is not int or config[key]<1:
            raise ValueError(f'{key} must be a positive integer')
    if type(config['seed']) is not int or config['seed']<0:
        raise ValueError('Seed must be nonnegative')
    for key in ['learning_rate','gradient_clip_norm','standardized_feature_clip']:
        if type(config[key]) not in (int,float) or not np.isfinite(config[key]) or config[key]<=0:
            raise ValueError(f'{key} must be finite and positive')
    if not np.isfinite(config['weight_decay']) or config['weight_decay']<0:
        raise ValueError('Weight decay must be nonnegative')
    for key in ['dropout','id_dropout']:
        if type(config[key]) not in (int,float) or not 0<=config[key]<1:
            raise ValueError(f'{key} must lie in [0,1)')
    for key in ['dimensions','validation_epochs']:
        values=config[key]
        if not values or any(type(value) is not int or value<1 for value in values) or sorted(set(values))!=values:
            raise ValueError(f'{key} must be sorted, unique positive integers')
    if max(config['validation_epochs'])>config['epochs']:
        raise ValueError('Validation checkpoints exceed training epochs')
    holdout=config['reserved_confirmatory_holdout']
    if (utc_epoch(holdout['cutoff_utc'])!=1640995200 or utc_epoch(holdout['label_end_utc'])!=1672531200
            or holdout['status']!='reserved_not_built_or_scored'):
        raise ValueError('The unexamined 2022 holdout must remain reserved')
    contract=json.loads((ROOT/'configs/two_tower_features.json').read_text())
    if contract['user_numeric_fields']!=USER_FEATURES or contract['item_numeric_fields']!=ITEM_FEATURES:
        raise ValueError('Code and frozen feature contract disagree')


def code_hashes():
    names=['src/models/two_tower.py','src/evaluation/run_two_tower.py',
           'configs/two_tower_features.json','configs/temporal_protocol.json']
    hashes={name:baseline.digest(ROOT/name) for name in names}
    hashes.update(baseline.code_hashes())
    hashes.update({str(path.relative_to(ROOT)):baseline.digest(path) for path in sorted(SQL_DIR.glob('*.sql'))})
    return hashes


def load_features(conn,feature_schema,ids,kind):
    if kind not in ('user','item'):
        raise ValueError('Feature kind must be user or item')
    requested=np.asarray(ids,dtype=np.int64)
    if len(requested)==0 or np.any(requested<=0) or np.any(np.diff(requested)<=0):
        raise ValueError('Requested feature IDs must be positive, sorted, and unique')
    filename='001_user_features.sql' if kind=='user' else '002_item_features.sql'
    query=sql.SQL((SQL_DIR/filename).read_text()).format(feature_schema=sql.Identifier(feature_schema))
    rows=conn.execute(query,{'ids':requested.astype(int).tolist()}).fetchall()
    row_ids=np.array([row[0] for row in rows],dtype=np.int64)
    if not np.array_equal(row_ids,requested):
        raise ValueError('Requested entity is absent from its pre-cutoff snapshot')
    fields=USER_FEATURES if kind=='user' else ITEM_FEATURES
    numeric=np.array([[float(value) if value is not None else np.nan for value in row[1:-1]] for row in rows])
    if numeric.shape[1]!=len(fields):
        raise ValueError('SQL feature columns differ from the frozen contract')
    return FeatureRows(row_ids,numeric,[row[-1] for row in rows])


def features_hash(rows):
    hasher=hashlib.sha256()
    hasher.update(rows.ids.astype('<i8').tobytes())
    hasher.update(np.asarray(rows.numeric,dtype='<f8').tobytes())
    hasher.update(json.dumps(rows.genres,sort_keys=True,separators=(',',':')).encode())
    return hasher.hexdigest()


def truth_hash(truth):
    return hashlib.sha256(json.dumps([[u,sorted(truth[u])] for u in sorted(truth)],separators=(',',':')).encode()).hexdigest()


def numeric_diagnostics(scaler,rows,fields):
    imputed=np.where(np.isnan(rows.numeric),scaler.median,rows.numeric)
    unbounded=(imputed-scaler.mean)/scaler.scale
    return {name:{'missing':int(np.isnan(rows.numeric[:,col]).sum()),
                  'clipped':int((np.abs(unbounded[:,col])>scaler.clip).sum()),
                  'maximum_absolute_standardized_before_clip':float(np.abs(unbounded[:,col]).max())}
            for col,name in enumerate(fields)}


def norm_summary(vectors):
    if len(vectors)==0:
        return None
    norms=np.linalg.norm(vectors,axis=1)
    return {'rows':len(vectors),'minimum':float(norms.min()),'median':float(np.median(norms)),
            'p95':float(np.quantile(norms,.95)),'maximum':float(norms.max())}


def evaluate(fitted,inputs,truth,user_rows,item_rows,config):
    if inputs.split!='validation':
        raise ValueError('Two-tower runner cannot score a test split')
    if not np.array_equal(user_rows.ids,inputs.users) or not np.array_equal(item_rows.ids,inputs.movie_ids):
        raise ValueError('Encoded feature ordering differs from evaluation IDs')
    started=perf_counter()
    user_vectors,known_users=fitted.encode(user_rows,'user')
    item_vectors,known_items=fitted.encode(item_rows,'item')
    predictions={}
    count=0; total=0.0; square_total=0.0; minimum=float('inf'); maximum=-float('inf')
    intercept=float(fitted.model.intercept)
    for start in range(0,len(inputs.users),config['evaluation_batch_size']):
        end=min(start+config['evaluation_batch_size'],len(inputs.users))
        scores=(user_vectors[start:end]@item_vectors.T)/float(np.sqrt(fitted.dimensions))+intercept
        if not np.isfinite(scores).all():
            raise ValueError('Nonfinite two-tower logits')
        count+=scores.size
        total+=float(scores.sum(dtype=np.float64))
        square_total+=float(np.einsum('ij,ij->',scores,scores,dtype=np.float64))
        minimum=min(minimum,float(scores.min())); maximum=max(maximum,float(scores.max()))
        for offset,user in enumerate(inputs.users[start:end]):
            row=start+offset
            predictions[int(user)]=top_k(scores[offset],inputs.movie_ids,inputs.seen[row],max(config['ks']))
            if len(predictions[int(user)])!=min(max(config['ks']),int(inputs.candidate_counts[row])):
                raise ValueError('Top-K dropped candidates or users')
        if start%(config['evaluation_batch_size']*32)==0:
            print(f'Validation tower d={fitted.dimensions} epoch={fitted.epoch}: {end}/{len(inputs.users)} users',flush=True)
    averages=evaluate_rankings(predictions,truth,config['ks'])
    per_user={str(user):{str(k):asdict(binary_metrics_at_k(predictions[user],truth[user],k))
                        for k in config['ks']} for user in predictions}
    segments={}
    for name,mask in [('known_user',known_users),('unknown_user',~known_users)]:
        users=inputs.users[mask].astype(int).tolist()
        if users:
            metrics=evaluate_rankings({u:predictions[u] for u in users},{u:truth[u] for u in users},config['ks'])
            segments[name]={'users':len(users),'metrics':{str(k):asdict(value) for k,value in metrics.items()}}
    fitted_item_set=set(fitted.item_ids)
    truth_support={name:0 for name in ['known_user_known_item','known_user_unknown_item','unknown_user_known_item','unknown_user_unknown_item']}
    hit_support=dict.fromkeys(truth_support,0)
    for row,user in enumerate(inputs.users):
        prefix='known_user' if known_users[row] else 'unknown_user'
        hits=truth[int(user)]&set(predictions[int(user)][:20])
        for item in truth[int(user)]:
            name=prefix+('_known_item' if item in fitted_item_set else '_unknown_item')
            truth_support[name]+=1
            hit_support[name]+=int(item in hits)
    logit_mean=total/count
    result={'model_id':f'tower_d{fitted.dimensions}_e{fitted.epoch}',
        'dimensions':fitted.dimensions,'epoch':fitted.epoch,'split':'validation',
        'metrics':{str(k):asdict(value) for k,value in averages.items()},
        'users':len(inputs.users),'positive_labels':sum(map(len,truth.values())),
        'catalog_movies':len(inputs.movie_ids),'exhaustive_candidate_scores':int(inputs.candidate_counts.sum()),
        'input_sha256':inputs.fingerprint(),'truth_sha256':truth_hash(truth),
        'unknown_user_ids':int((~known_users).sum()),'unknown_item_ids':int((~known_items).sum()),
        'truth_pairs_by_id_support':truth_support,'hits_at_20_by_id_support':hit_support,
        'user_id_segments':segments,
        'representation_norms':{'known_users':norm_summary(user_vectors[known_users]),
            'unknown_users':norm_summary(user_vectors[~known_users]),'items':norm_summary(item_vectors)},
        'logits_before_seen_mask':{'count':count,'minimum':minimum,'maximum':maximum,'mean':logit_mean,
                                 'standard_deviation':float(np.sqrt(max(square_total/count-logit_mean**2,0)))},
        'maximum_score_batch_shape':[min(config['evaluation_batch_size'],len(inputs.users)),len(inputs.movie_ids)],
        'evaluation_seconds':perf_counter()-started,
        'interpretation':'Development validation, not an independent or confirmatory test result'}
    return result,per_user


def choose_checkpoint(results):
    return min(results,key=lambda row:(-row['metrics']['20']['ndcg'],-row['metrics']['20']['recall'],row['model_id']))


def reference_results(conn,config,parts,inputs,truth,artifacts):
    """Replay archived winners on CURRENT truth, not just an incomplete old hash."""
    report_path=ROOT/config['baseline_validation_report']
    report=json.loads(report_path.read_text())
    selection=json.loads((report_path.parent/'selection.json').read_text())
    baseline.check_selection(selection,report['configuration'])
    if selection['validation_report_sha256']!=baseline.digest(report_path):
        raise ValueError('Archived baseline report was modified')
    if selection['selected']!=baseline.choose_models(report['results']):
        raise ValueError('Archived reference selections differ from validation winners')
    if baseline.source_identity(conn,config['dataset_schema'],parts)!=selection['source_identity']:
        raise ValueError('Baseline and two-tower source builds differ')
    if report['configuration']['ks']!=config['ks']:
        raise ValueError('Baseline metrics do not share K values')
    cosine_path=ROOT/next(name for name in selection['artifact_sha256'] if name.endswith('cosine.npz'))
    cosine=ItemCosine.load(cosine_path)
    references=[]
    for family,spec in selection['selected'].items():
        archived=next(row for row in report['results'] if row['specification']==spec)
        if archived['input_sha256']!=inputs.fingerprint():
            raise ValueError('Baseline cohort or candidates differ')
        mf=FittedMF.load(cosine_path.parent/f"{spec['model_id']}.npz") if family=='matrix_factorization' else None
        replay,per_user=baseline.evaluate(inputs,truth,report['configuration'],spec,cosine=cosine,mf=mf)
        for k,metrics in replay['metrics'].items():
            for name,value in metrics.items():
                if not np.isclose(value,archived['metrics'][k][name],rtol=0,atol=1e-12):
                    raise ValueError('Replayed reference metrics disagree with archived validation')
        replay['truth_sha256']=truth_hash(truth)
        references.append(replay)
        baseline.write_new(artifacts/f"reference_{spec['model_id']}_users.json",per_user)
    return {'validation_report_sha256':baseline.digest(report_path),'selection_sha256':baseline.digest(report_path.parent/'selection.json'),
            'replayed_on_same_truth':True,'results':references}


def run_experiment(conn,config,output,artifacts,parts):
    started=perf_counter()
    hashes=code_hashes()
    identity=baseline.source_identity(conn,config['dataset_schema'],parts)
    # Persist the complete grid and holdout reservation BEFORE exports/fitting.
    baseline.write_new(output/'plan.json',{'status':'predeclared_before_training','recorded_at_utc':baseline.timestamp(),
        'configuration':config,'code_sha256':hashes,'source_identity':identity,
        'planned_checkpoint_evaluations':len(config['dimensions'])*len(config['validation_epochs']),
        'test_truth_access_authorized':False})
    pairs=baseline.stream_array(conn,baseline.query('004_training_pairs.sql',config['dataset_schema']),columns=3)
    user_ids=np.unique(pairs[:,0]); item_ids=np.unique(pairs[:,1])
    train_users=load_features(conn,parts['train']['feature_schema'],user_ids,'user')
    train_items=load_features(conn,parts['train']['feature_schema'],item_ids,'item')
    inputs=baseline.load_inputs(conn,config['dataset_schema'],parts['validation'])
    validation_users=load_features(conn,parts['validation']['feature_schema'],inputs.users,'user')
    validation_items=load_features(conn,parts['validation']['feature_schema'],inputs.movie_ids,'item')
    truth=baseline.load_truth(conn,config['dataset_schema'],'validation',inputs)
    references=reference_results(conn,config,parts,inputs,truth,artifacts)
    results=[]; fitting={}; checkpoint_hashes={}
    for dimensions in config['dimensions']:
        fit_started=perf_counter()
        fitted=FittedTwoTower.initialize(pairs,train_users,train_items,config,dimensions)
        def checkpoint(model,losses):
            model_id=f'tower_d{dimensions}_e{model.epoch}'
            path=artifacts/f'{model_id}.npz'
            model.save(path)
            restored=FittedTwoTower.load(path)
            # CPU inference uses the serialized model, not hidden training state.
            result,per_user=evaluate(restored,inputs,truth,validation_users,validation_items,config)
            result['checkpoint_sha256']=baseline.digest(path)
            checkpoint_hashes[str(path.relative_to(ROOT))]=result['checkpoint_sha256']
            results.append(result)
            baseline.write_new(artifacts/f'{model_id}_users.json',per_user)
            baseline.write_new(output/f'{model_id}.json',{'status':'completed','evaluation':result,'training_losses_so_far':losses})
            print(json.dumps(result['metrics']),flush=True)
        losses=train_epochs(fitted,pairs,train_users,train_items,checkpoint)
        fitting[str(dimensions)]={'training_rows':len(pairs),'positive_rows':int(pairs[:,2].sum()),
            'unique_users':len(user_ids),'unique_items':len(item_ids),
            'positive_supported_items':len(np.unique(pairs[pairs[:,2]==1,1])),
            'genre_vocabulary':fitted.genres,'losses':losses,'fit_and_validation_seconds':perf_counter()-fit_started,
            'validation_numeric_diagnostics':{'user':numeric_diagnostics(fitted.user_scaler,validation_users,USER_FEATURES),
                                              'item':numeric_diagnostics(fitted.item_scaler,validation_items,ITEM_FEATURES)},
            'validation_genre_labels_outside_vocabulary':sum(len(set(row)-set(fitted.genres)) for row in validation_items.genres)}
    if len(results)!=len(config['dimensions'])*len(config['validation_epochs']):
        raise ValueError('Executed checkpoint grid differs from the predeclared plan')
    selected=choose_checkpoint(results)
    if code_hashes()!=hashes or baseline.source_identity(conn,config['dataset_schema'],parts)!=identity:
        raise ValueError('Code or frozen source build changed during the experiment')
    report={'status':'completed','phase':'development_validation_only','configuration':config,
        'recorded_at_utc':baseline.timestamp(),'seconds':perf_counter()-started,'code_sha256':hashes,
        'source_identity':identity,'fitting':fitting,'results':results,'references':references,
        'feature_sha256':{'training_users':features_hash(train_users),'training_items':features_hash(train_items),
                          'validation_users':features_hash(validation_users),'validation_items':features_hash(validation_items)},
        'training_pairs_sha256':hashlib.sha256(np.asarray(pairs,dtype='<i8').tobytes()).hexdigest(),
        'environment':{'python':platform.python_version(),'numpy':np.__version__,'torch':torch.__version__,
                       'postgresql':conn.execute('SHOW server_version').fetchone()[0]},
        'test_evaluated':False,'reserved_2022_holdout_built_or_scored':False}
    baseline.write_new(output/'validation.json',report)
    selection={'status':'selected_on_development_validation','selected_model_id':selected['model_id'],
        'selection_rule':'Maximum validation NDCG@20, then Recall@20, then lexical model ID',
        'configuration':config,'selected_at_utc':baseline.timestamp(),
        'validation_report_sha256':baseline.digest(output/'validation.json'),'plan_sha256':baseline.digest(output/'plan.json'),
        'code_sha256':hashes,'artifact_sha256':checkpoint_hashes,
        'confirmatory_test_result':None,'reserved_holdout':config['reserved_confirmatory_holdout']}
    baseline.write_new(output/'selection.json',selection)
    return report,selection


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database',default='movielens_full')
    parser.add_argument('--config',type=Path,default=ROOT/'configs/two_tower.json')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    config=json.loads(args.config.read_text()); validate_config(config)
    output=args.output.resolve(); output.mkdir(parents=True,exist_ok=False)
    artifacts=ROOT/'artifacts/two_tower'/output.name; artifacts.mkdir(parents=True,exist_ok=False)
    try:
        with psycopg.connect(**baseline.connection_options(args.database),autocommit=True) as conn:
            with conn.transaction():
                conn.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY')
                conn.execute("SET LOCAL work_mem='64MB'")
                conn.execute('SET LOCAL max_parallel_workers_per_gather=0')
                parts=baseline.check_protocol(conn,config['dataset_schema'])
                run_experiment(conn,config,output,artifacts,parts)
    except Exception as exc:
        baseline.write_new(output/'failure.json',{'status':'failed','error_type':type(exc).__name__,
            'error':str(exc),'failed_at_utc':baseline.timestamp()})
        raise


if __name__=='__main__':
    main()

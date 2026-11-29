"""Milestone 8: predeclared validation experiments, then one frozen 2022 test.

Validation must finish before confirm can build/read the reserved holdout. A
workspace-wide access marker blocks retries under another run name. Original
M6/M7 code, datasets, models, and reports remain unchanged.
"""

import argparse
import copy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import psycopg
from psycopg import sql

from src.evaluation import run_baselines as base
from src.evaluation import run_two_tower as tower_run
from src.evaluation.metrics import binary_metrics_at_k,evaluate_rankings
from src.features import build_sql_features as features
from src.data import build_temporal_datasets as datasets
from src.models.baselines import ItemCosine,FittedMF,lookup_ids,top_k
from src.models.research_tower import ResearchTower,ABLATIONS
from src.models.two_tower import train_epochs

ROOT=Path(__file__).resolve().parents[2]


def access_marker():
    return ROOT/'experiments/holdout_2022_access.json'


def code_hashes():
    hashes=tower_run.code_hashes()
    names=['src/models/research_tower.py','src/evaluation/run_research.py',
           'src/evaluation/research_analysis.py','src/evaluation/summarize_research.py',
           'src/data/build_confirmatory_holdout.py','src/features/build_sql_features.py',
           'src/data/build_temporal_datasets.py','configs/features.json','configs/two_tower.json']
    names += [str(path.relative_to(ROOT)) for path in sorted((ROOT/'sql/holdout').glob('*.sql'))]
    names += [str(path.relative_to(ROOT)) for path in sorted((ROOT/'sql/features').glob('*.sql'))]
    return {**hashes,**{name:base.digest(ROOT/name) for name in names}}


def validate_config(config):
    datasets.validate_schema(config['dataset_schema']); datasets.validate_schema(config['holdout_schema'])
    features.validate_schema(config['holdout_feature_schema'])
    if config['seeds']!=[42,43,44] or config['selection_seed']!=42:
        raise ValueError('The three paired seeds and seed42 selection are fixed')
    if config['ablations']!=['full','no_genres','no_user_history','no_item_statistics','no_ids']:
        raise ValueError('Use the frozen five ablation recipes')
    if config['ks']!=[10,20] or config['selection_metric']!='ndcg@20':
        raise ValueError('Metric definitions are frozen')
    if config['base_overrides']!={'dimensions':32,'epochs':1}:
        raise ValueError('Matched comparisons use dimension32 and one epoch')
    if datasets.utc_epoch(config['cutoff_utc'])!=1640995200 or datasets.utc_epoch(config['label_end_utc'])!=1672531200:
        raise ValueError('Confirm only the reserved 2022 window')
    if config['holdout_split']!='confirmatory_2022' or config['positive_rating_threshold']!=4.0 or config['minimum_history_ratings']!=5:
        raise ValueError('The original warm-history observed-positive cohort rules must remain fixed')
    if config['user_history_bins']!=[5,20,100,500] or config['item_rating_count_bins']!=[1,20,200] or config['recent_user_days']!=90:
        raise ValueError('Segment boundaries must be fixed before access')
    if config['primary_comparator']!='cosine_n40_w0.9' or config['bootstrap_replicates']!=1000 or config['bootstrap_seed']!=42:
        raise ValueError('The primary comparator and uncertainty protocol are fixed')
    allowed={'dimensions','learning_rate','weight_decay','batch_size','id_dropout'}
    seen=set()
    for sweep in config['sweeps']:
        name=sweep['recipe_id']; field=sweep['field']; value=sweep['value']
        if name in seen or name in ABLATIONS or not name.replace('_','').isalnum() or field not in allowed:
            raise ValueError('Invalid or duplicate one-factor sweep')
        seen.add(name)
        if field in ['dimensions','batch_size'] and (type(value) is not int or value<1):
            raise ValueError('Dimensions/batch size must be positive integers')
        if field not in ['dimensions','batch_size']:
            if type(value) not in (int,float) or not np.isfinite(value) or value<0 or (field=='learning_rate' and value==0):
                raise ValueError('Invalid optimization sweep')
            if field=='id_dropout' and value>=1:
                raise ValueError('ID dropout must be below one')
    if len(config['sweeps'])!=8:
        raise ValueError('Exactly eight predeclared one-factor sweeps are required')


def cells(config):
    result=[{'recipe_id':ablation,'kind':'ablation','ablation':ablation,'seed':seed,'overrides':{}}
            for ablation in config['ablations'] for seed in config['seeds']]
    result += [{'recipe_id':s['recipe_id'],'kind':'sweep','ablation':'full','seed':config['selection_seed'],
                'overrides':{s['field']:s['value']}} for s in config['sweeps']]
    return result


def configuration_for(cell,config,base_configuration=None):
    value=copy.deepcopy(base_configuration) if base_configuration is not None else json.loads((ROOT/config['tower_configuration']).read_text())
    dimensions=cell['overrides'].get('dimensions',config['base_overrides']['dimensions'])
    value.update(epochs=1,validation_epochs=[1],dimensions=[dimensions],seed=cell['seed'],ablation=cell['ablation'])
    value.update({key:item for key,item in cell['overrides'].items() if key!='dimensions'})
    return value,dimensions


def choose(results,seed):
    candidates=[row for row in results if row['seed']==seed]
    if not candidates:
        raise ValueError('No eligible selection-seed result')
    return min(candidates,key=lambda row:(-row['metrics']['20']['ndcg'],-row['metrics']['20']['recall'],row['model_id']))


def archive_checks(config):
    report_path=ROOT/config['tower_validation_report']
    report=json.loads(report_path.read_text()); selection=json.loads((report_path.parent/'selection.json').read_text())
    if report['code_sha256']!=tower_run.code_hashes() or selection['validation_report_sha256']!=base.digest(report_path):
        raise ValueError('Archived tower code/report changed')
    for name,expected in selection['artifact_sha256'].items():
        if base.digest(ROOT/name)!=expected:
            raise ValueError('Archived tower checkpoint changed')
    baseline_path=ROOT/report['configuration']['baseline_validation_report']
    baseline_report=json.loads(baseline_path.read_text())
    baseline_selection=json.loads((baseline_path.parent/'selection.json').read_text())
    base.check_selection(baseline_selection,baseline_report['configuration'])
    if baseline_selection['validation_report_sha256']!=base.digest(baseline_path):
        raise ValueError('Archived baseline validation report changed')
    if base.choose_models(baseline_report['results'])!=baseline_selection['selected']:
        raise ValueError('Baseline references differ from validation winners')
    return report,baseline_report,baseline_selection


def source_counts(conn):
    return {table:conn.execute(sql.SQL('SELECT COUNT(*) FROM clean.{}').format(sql.Identifier(table))).fetchone()[0]
            for table in ['ratings','movies','tags','links']}


def score_model(inputs,truth,config,spec,fitted=None,user_rows=None,item_rows=None,cosine=None,mf=None):
    started=perf_counter(); family=spec['family']; predictions={}
    if family=='two_tower':
        if not np.array_equal(user_rows.ids,inputs.users) or not np.array_equal(item_rows.ids,inputs.movie_ids):
            raise ValueError('Feature alignment differs from the common evaluation input')
        uv,known_users=fitted.encode(user_rows,'user'); iv,known_items=fitted.encode(item_rows,'item')
    if family=='item_cosine':
        weights=cosine.weights_for_catalog(inputs.movie_ids,spec['neighbors'])
        profiles=cosine.profiles(inputs.positive_history); support=profiles.sum(axis=1)
    for start in range(0,len(inputs.users),config['evaluation_batch_size']):
        end=min(start+config['evaluation_batch_size'],len(inputs.users))
        if family=='two_tower':
            scores=uv[start:end]@iv.T/float(np.sqrt(fitted.dimensions))+float(fitted.model.intercept)
        elif family=='popularity':
            scores=np.broadcast_to(inputs.popularity,(end-start,len(inputs.movie_ids)))
        elif family=='item_cosine':
            personalized=np.asarray(weights@profiles[start:end].T).T/np.maximum(support[start:end,None],1)
            scores=spec['weight']*personalized+(1-spec['weight'])*inputs.popularity[None,:]
        elif family=='matrix_factorization':
            scores=mf.score(inputs.users[start:end],inputs.movie_ids,inputs.popularity,spec['weight'])
        else:
            raise ValueError('Unknown model family')
        for offset,user in enumerate(inputs.users[start:end]):
            row=start+offset
            ranked=top_k(scores[offset],inputs.movie_ids,inputs.seen[row],max(config['ks']))
            if len(ranked)!=min(max(config['ks']),int(inputs.candidate_counts[row])):
                raise ValueError('Candidate pool dropped a user or eligible movie')
            predictions[int(user)]=ranked
    averages=evaluate_rankings(predictions,truth,config['ks'])
    per_user={int(user):{str(k):asdict(binary_metrics_at_k(ranked,truth[user],k)) for k in config['ks']}
              for user,ranked in predictions.items()}
    result={'model_id':spec['model_id'],'specification':spec,'split':inputs.split,
        'metrics':{str(k):asdict(value) for k,value in averages.items()},'users':len(inputs.users),
        'positive_labels':sum(map(len,truth.values())),'catalog_movies':len(inputs.movie_ids),
        'exhaustive_candidates':int(inputs.candidate_counts.sum()),'input_sha256':inputs.fingerprint(),
        'truth_sha256':tower_run.truth_hash(truth),'seconds':perf_counter()-started}
    if family=='two_tower':
        result.update(unknown_user_ids=int((~known_users).sum()),unknown_item_ids=int((~known_items).sum()))
    return result,predictions,per_user


def groups_for_analysis(conn,feature_schema,inputs,fitted,positive_item_ids,config):
    users={int(u):int(count) for u,count in zip(inputs.users,inputs.history_counts)}
    def history_group(count):
        return '5-19' if count<20 else '20-99' if count<100 else '100-499' if count<500 else '500+'
    known_users=set(fitted.user_ids)
    user_groups={'history_count':{u:history_group(count) for u,count in users.items()},
                 'training_user_id':{u:'known' if u in known_users else 'unknown' for u in users}}
    recency=dict(conn.execute(sql.SQL('SELECT user_id,days_since_last_rating FROM {}.user_features WHERE user_id=ANY(%s)').format(
        sql.Identifier(feature_schema)),(list(users),)).fetchall())
    if set(recency)!=set(users):
        raise ValueError('User segment history is incomplete')
    user_groups['recency']={u:'within_90_days' if recency[u]<=config['recent_user_days'] else 'over_90_days' for u in users}
    counts=dict(conn.execute(sql.SQL('SELECT movie_id,rating_count FROM {}.movie_features').format(sql.Identifier(feature_schema))).fetchall())
    if not set(inputs.movie_ids)<=set(counts):
        raise ValueError('Item segment support is incomplete')
    known_items=set(fitted.item_ids); positives=set(positive_item_ids)
    item_groups={'prior_rating_count':{},'training_item_id':{},'positive_training_support':{}}
    for movie in inputs.movie_ids:
        movie=int(movie); count=counts[movie]
        item_groups['prior_rating_count'][movie]='1-19' if count<20 else '20-199' if count<200 else '200+'
        item_groups['training_item_id'][movie]='known' if movie in known_items else 'unknown'
        item_groups['positive_training_support'][movie]='positive_supported' if movie in positives else 'sampled_only' if movie in known_items else 'unknown_id'
    return user_groups,item_groups


def run_validation(conn,config,output,artifacts,parts):
    from src.evaluation.research_analysis import ablation_summary
    if access_marker().exists():
        raise ValueError('Reserved holdout was accessed; do not start a new tuning cycle')
    started=perf_counter(); hashes=code_hashes(); grid=cells(config)
    tower_configuration=json.loads((ROOT/config['tower_configuration']).read_text())
    tower_configuration_sha=base.digest(ROOT/config['tower_configuration'])
    resolved=[configuration_for(cell,config,tower_configuration) for cell in grid]
    archived,baseline_report,baseline_selection=archive_checks(config)
    identity=base.source_identity(conn,config['dataset_schema'],parts)
    if identity!=archived['source_identity']:
        raise ValueError('Original snapshot builds changed')
    counts=source_counts(conn)
    base.write_new(output/'plan.json',{'status':'predeclared_before_fitting','configuration':config,
        'cells':grid,'code_sha256':hashes,'recorded_at_utc':base.timestamp(),'source_identity':identity,
        'resolved_tower_configurations':[{'cell':cell,'configuration':cfg,'dimensions':dimension}
                                         for cell,(cfg,dimension) in zip(grid,resolved)],
        'tower_configuration_sha256':tower_configuration_sha,
        'source_counts':counts,'primary_criterion':'Lower endpoint of two-sided user-paired 95% percentile bootstrap NDCG@20 difference versus fixed cosine > 0',
        'secondary_findings':'Other metrics/comparisons/segments are exploratory; no multiplicity-adjusted confirmatory claims'})
    pairs=base.stream_array(conn,base.query('004_training_pairs.sql',config['dataset_schema']),columns=3)
    train_users=tower_run.load_features(conn,parts['train']['feature_schema'],np.unique(pairs[:,0]),'user')
    train_items=tower_run.load_features(conn,parts['train']['feature_schema'],np.unique(pairs[:,1]),'item')
    inputs=base.load_inputs(conn,config['dataset_schema'],parts['validation'])
    user_rows=tower_run.load_features(conn,parts['validation']['feature_schema'],inputs.users,'user')
    item_rows=tower_run.load_features(conn,parts['validation']['feature_schema'],inputs.movie_ids,'item')
    truth=base.load_truth(conn,config['dataset_schema'],'validation',inputs)
    if tower_run.features_hash(train_users)!=archived['feature_sha256']['training_users'] or tower_run.features_hash(train_items)!=archived['feature_sha256']['training_items']:
        raise ValueError('Training features changed since the reference experiment')
    results=[]; paths={}
    for index,cell in enumerate(grid,1):
        cfg,dimension=resolved[index-1]
        name=f"{cell['recipe_id']}_seed{cell['seed']}"
        print(f'Validation fit {index}/{len(grid)}: {name}',flush=True)
        fitted=ResearchTower.initialize(pairs,train_users,train_items,cfg,dimension)
        path=artifacts/f'{name}.npz'
        # Training duration is fixed; score only the completed one-epoch model.
        losses=train_epochs(fitted,pairs,train_users,train_items,lambda model,losses:None)
        fitted.save(path); fitted=ResearchTower.load(path)
        spec={'family':'two_tower','model_id':name,'recipe_id':cell['recipe_id'],'seed':cell['seed'],
              'ablation':cell['ablation'],'kind':cell['kind'],'dimensions':dimension,'overrides':cell['overrides']}
        result,predictions,per_user=score_model(inputs,truth,cfg,spec,fitted,user_rows,item_rows)
        result.update(recipe_id=cell['recipe_id'],seed=cell['seed'],ablation=cell['ablation'],kind=cell['kind'],
                      training_losses=losses,checkpoint_sha256=base.digest(path))
        if cell['recipe_id']=='full' and cell['seed']==42:
            reference=next(row for row in archived['results'] if row['model_id']=='tower_d32_e1')
            if result['input_sha256']!=reference['input_sha256'] or result['truth_sha256']!=reference['truth_sha256']:
                raise ValueError('Matched control uses a different validation population')
            for k,metrics in result['metrics'].items():
                for metric,value in metrics.items():
                    if not np.isclose(value,reference['metrics'][k][metric],rtol=0,atol=1e-12):
                        raise ValueError('Full seed42 control failed to reproduce the archived checkpoint')
        results.append(result); paths[name]=str(path.relative_to(ROOT))
        base.write_new(output/f'{name}.json',result)
        base.write_new(artifacts/f'{name}_predictions.json',predictions)
        base.write_new(artifacts/f'{name}_users.json',per_user)
        print(json.dumps(result['metrics']['20']),flush=True)
    if len(results)!=len(grid) or code_hashes()!=hashes or base.digest(ROOT/config['tower_configuration'])!=tower_configuration_sha:
        raise ValueError('Experiment scope or code changed during validation')
    best=choose(results,config['selection_seed'])
    report={'status':'completed','phase':'validation','configuration':config,'results':results,
        'ablation_summary':ablation_summary(results),'code_sha256':hashes,'source_identity':identity,'source_counts':counts,
        'seconds':perf_counter()-started,'completed_at_utc':base.timestamp(),'archive_control_reproduced':True,
        'input_sha256':inputs.fingerprint(),'truth_sha256':tower_run.truth_hash(truth),
        'positive_training_item_ids_sha256':hashlib.sha256(np.unique(pairs[pairs[:,2]==1,1]).astype('<i8').tobytes()).hexdigest()}
    base.write_new(output/'validation.json',report)
    chosen_path=paths[best['model_id']]
    comparator_paths={name:path for name,path in [('cosine',next(key for key in baseline_selection['artifact_sha256'] if key.endswith('cosine.npz'))),
                      ('matrix_factorization',next(key for key in baseline_selection['artifact_sha256'] if key.endswith('mf_d16.npz')))]}
    freeze={'status':'frozen_before_2022_access','configuration':config,'selected':best['specification'],
        'model_paths':{'two_tower':chosen_path,**comparator_paths},
        'artifact_sha256':{name:base.digest(ROOT/name) for name in [chosen_path,*comparator_paths.values()]},
        'comparators':baseline_selection['selected'],'baseline_configuration':baseline_report['configuration'],
        'source_identity':identity,'source_counts':counts,'code_sha256':hashes,
        'validation_sha256':base.digest(output/'validation.json'),'plan_sha256':base.digest(output/'plan.json'),
        'archive_validation_sha256':base.digest(ROOT/config['tower_validation_report']),
        'frozen_at_utc':base.timestamp(),'primary_comparator':config['primary_comparator'],
        'tower_configuration_sha256':tower_configuration_sha,
        'primary_criterion':'paired_user_NDCG20_difference_95_percentile_lower_bound_gt_zero',
        'interval_method':'1000 pairs of user resamples with replacement, seed42, two-sided 2.5/97.5 percentiles; conditional on fitted models/cohort',
        'refitting_allowed':False}
    base.write_new(output/'selection.json',freeze)
    print(f"Selection frozen: {best['model_id']}; reserved holdout not yet accessed",flush=True)
    return report,freeze


def verify_freeze(conn,config,output,parts):
    freeze=json.loads((output/'selection.json').read_text()); report=json.loads((output/'validation.json').read_text())
    if freeze['status']!='frozen_before_2022_access' or freeze['configuration']!=config or freeze['code_sha256']!=code_hashes():
        raise ValueError('Frozen protocol/code differs')
    if freeze['tower_configuration_sha256']!=base.digest(ROOT/config['tower_configuration']):
        raise ValueError('Referenced tower configuration changed')
    if freeze['validation_sha256']!=base.digest(output/'validation.json') or freeze['plan_sha256']!=base.digest(output/'plan.json'):
        raise ValueError('Frozen experiment reports changed')
    winner=choose(report['results'],config['selection_seed'])
    if winner['specification']!=freeze['selected']:
        raise ValueError('Frozen model is not the validation winner')
    if set(freeze['model_paths'].values())!=set(freeze['artifact_sha256']):
        raise ValueError('Frozen model paths are not bound to checkpoint hashes')
    if Path(freeze['model_paths']['two_tower']).name!=freeze['selected']['model_id']+'.npz':
        raise ValueError('Selected checkpoint path differs from its recipe')
    if freeze['artifact_sha256'][freeze['model_paths']['two_tower']]!=winner['checkpoint_sha256']:
        raise ValueError('Selected checkpoint hash differs from its validation record')
    _,baseline_report,baseline_selection=archive_checks(config)
    if freeze['comparators']!=baseline_selection['selected'] or freeze['baseline_configuration']!=baseline_report['configuration']:
        raise ValueError('Frozen comparator recipes changed')
    for family in ['cosine','matrix_factorization']:
        if freeze['model_paths'][family] not in baseline_selection['artifact_sha256']:
            raise ValueError('Comparator checkpoint path differs from its archived selection')
    if freeze['source_identity']!=base.source_identity(conn,config['dataset_schema'],parts) or freeze['source_counts']!=source_counts(conn):
        raise ValueError('Frozen sources changed')
    if freeze['archive_validation_sha256']!=base.digest(ROOT/config['tower_validation_report']):
        raise ValueError('Archive changed after freezing')
    for name,expected in freeze['artifact_sha256'].items():
        if base.digest(ROOT/name)!=expected:
            raise ValueError('Frozen fitted weights changed')
    return freeze


def confirm(conn,config,output,artifacts,parts):
    from src.data.build_confirmatory_holdout import build_holdout
    from src.evaluation.research_analysis import summarize_segments,paired_bootstrap
    started=perf_counter()
    freeze=verify_freeze(conn,config,output,parts)
    if access_marker().exists():
        raise ValueError('The reserved holdout already has an access record, including other run names')
    for schema in [config['holdout_schema'],config['holdout_feature_schema']]:
        if conn.execute('SELECT 1 FROM pg_namespace WHERE nspname=%s',(schema,)).fetchone():
            raise ValueError('Reserved holdout/snapshot already exists; do not call it unexamined')
    base.write_new(access_marker(),{'status':'access_started_once','selection_sha256':base.digest(output/'selection.json'),
        'run':str(output.relative_to(ROOT)),'source_identity':freeze['source_identity'],'started_at_utc':base.timestamp(),
        'cutoff_utc':config['cutoff_utc'],'label_end_utc':config['label_end_utc'],
        'policy':'Workspace-wide single attempt; no tuning or unrecorded retry under a new run name'})
    base.write_new(output/'confirmation_started.json',{'access_marker_sha256':base.digest(access_marker()),
        'selection_sha256':base.digest(output/'selection.json'),'started_at_utc':base.timestamp()})
    snapshot_config=json.loads((ROOT/'configs/features.json').read_text())
    snapshot_config.update(snapshot_schema=config['holdout_feature_schema'],cutoff_utc=config['cutoff_utc'],
        example_users=1,example_movies=1,inspect_query_plans=False,
        purpose='Frozen confirmatory 2022 historical inference inputs; no fitting or target access')
    print('Building frozen pre-2022 features AFTER selection/access marker',flush=True)
    snapshot=features.build_snapshot(conn,config['holdout_feature_schema'],snapshot_config,
        lambda name:print(f'Pre2022: {name}',flush=True))
    base.write_new(output/'holdout_features.json',{'configuration':snapshot_config,'snapshot':snapshot})
    holdout=build_holdout(conn,config['holdout_schema'],config['holdout_feature_schema'],
        cutoff=datasets.utc_epoch(config['cutoff_utc']),label_end=datasets.utc_epoch(config['label_end_utc']),
        positive_threshold=config['positive_rating_threshold'],minimum_history=config['minimum_history_ratings'])
    base.write_new(output/'holdout_dataset.json',holdout)
    part={'split':config['holdout_split'],'feature_schema':config['holdout_feature_schema'],
          'positive_threshold':config['positive_rating_threshold']}
    with conn.transaction():
        conn.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY')
        conn.execute("SET LOCAL work_mem='64MB'");conn.execute('SET LOCAL max_parallel_workers_per_gather=0')
        inputs=base.load_inputs(conn,config['holdout_schema'],part)
        truth=base.load_truth(conn,config['holdout_schema'],part['split'],inputs)
        truth_loaded=base.timestamp()
        user_rows=tower_run.load_features(conn,part['feature_schema'],inputs.users,'user')
        item_rows=tower_run.load_features(conn,part['feature_schema'],inputs.movie_ids,'item')
        fitted=ResearchTower.load(ROOT/freeze['model_paths']['two_tower'])
        cosine=ItemCosine.load(ROOT/freeze['model_paths']['cosine'])
        mf=FittedMF.load(ROOT/freeze['model_paths']['matrix_factorization'])
        # Support membership is from frozen supervised fitting, not current outcomes.
        pair_positives=base.stream_array(conn,sql.SQL('SELECT movie_id FROM {}.training_examples WHERE target_label=1 ORDER BY movie_id').format(
            sql.Identifier(config['dataset_schema'])),columns=1).ravel()
        ug,ig=groups_for_analysis(conn,part['feature_schema'],inputs,fitted,np.unique(pair_positives),config)
        specifications=[freeze['selected'],*freeze['comparators'].values()]
        results=[]; per_model={}
        for specification in specifications:
            print(f"Confirmatory scoring: {specification['model_id']}",flush=True)
            result,predictions,per_user=score_model(inputs,truth,fitted.config,specification,fitted,user_rows,item_rows,cosine,mf)
            result['segments']=summarize_segments(predictions,truth,ug,ig,config['ks'])
            results.append(result);per_model[result['model_id']]=per_user
            base.write_new(artifacts/f"confirm_{result['model_id']}_predictions.json",predictions)
            base.write_new(artifacts/f"confirm_{result['model_id']}_users.json",per_user)
        intervals=paired_bootstrap(per_model,config['primary_comparator'],config['bootstrap_seed'],config['bootstrap_replicates'])
    primary=intervals['differences'][freeze['selected']['model_id']]['ndcg']
    # Recheck selected artifacts/protocol after use, without any model optimization.
    verify_freeze(conn,config,output,parts)
    report={'status':'completed','phase':'confirmatory_2022','results':results,'configuration':config,
        'paired_user_bootstrap':intervals,'selection_sha256':base.digest(output/'selection.json'),
        'global_access_marker_sha256':base.digest(access_marker()),'frozen_at_utc':freeze['frozen_at_utc'],
        'truth_loaded_at_utc':truth_loaded,'completed_at_utc':base.timestamp(),'seconds':perf_counter()-started,
        'learned_artifacts_unchanged':True,'code_sha256':code_hashes(),
        'primary_result':{'metric':'ndcg@20','model':freeze['selected']['model_id'],
            'comparator':config['primary_comparator'],**primary,
            'criterion':'Lower 95% paired-user percentile interval endpoint > 0; conditional on these fitted models and cohort'},
        'scope':'One reserved historical 2022 confirmation; no reselection; all segment findings secondary/exploratory'}
    base.write_new(output/'confirmation.json',report)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['validate','confirm'])
    parser.add_argument('--database',default='movielens_full')
    parser.add_argument('--config',type=Path,default=ROOT/'configs/research.json')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();config=json.loads(args.config.read_text());validate_config(config)
    output=args.output.resolve();artifacts=ROOT/'artifacts/research'/output.name
    output.relative_to(ROOT)
    if args.phase=='validate':
        if access_marker().exists():
            raise ValueError('Holdout already accessed; a new run name cannot bypass that reservation')
        output.mkdir(parents=True,exist_ok=False);artifacts.mkdir(parents=True,exist_ok=False)
    try:
        with psycopg.connect(**base.connection_options(args.database),autocommit=True) as conn:
            parts=base.check_protocol(conn,config['dataset_schema'])
            if args.phase=='validate':
                with conn.transaction():
                    conn.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY')
                    conn.execute("SET LOCAL work_mem='64MB'");conn.execute('SET LOCAL max_parallel_workers_per_gather=0')
                    run_validation(conn,config,output,artifacts,parts)
            else:
                confirm(conn,config,output,artifacts,parts)
    except Exception as exc:
        path=output/f'{args.phase}_failure.json'
        if not path.exists():
            base.write_new(path,{'status':'failed','error_type':type(exc).__name__,'error':str(exc),'at_utc':base.timestamp()})
        raise


if __name__=='__main__':
    main()

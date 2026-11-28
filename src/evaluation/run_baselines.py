"""Run validation selection and frozen test evaluation as separate commands.

python -m src.evaluation.run_baselines validate --output experiments/baselines/RUN
python -m src.evaluation.run_baselines test --output experiments/baselines/RUN
Both commands use read-only PostgreSQL transactions. No test truth is loaded by
validation; test refuses changed configurations, code, or checkpoint hashes.
"""

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import psycopg
from psycopg import sql
import scipy
import torch

from src.data import build_temporal_datasets as datasets
from src.evaluation.metrics import binary_metrics_at_k, evaluate_rankings
from src.features.build_sql_features import connection_options
from src.models.baselines import FittedMF, ItemCosine, lookup_ids, popularity_scores, top_k

ROOT = Path(__file__).resolve().parents[2]
SQL_DIR = ROOT / 'sql/evaluation'


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_new(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def code_hashes():
    names = ['src/models/baselines.py', 'src/evaluation/run_baselines.py',
             'src/evaluation/metrics.py', 'configs/temporal_protocol.json']
    names += [str(path.relative_to(ROOT)) for path in sorted(SQL_DIR.glob('*.sql'))]
    return {name: digest(ROOT / name) for name in names}


def source_identity(conn, schema, parts):
    """Bind phases to the same local database and immutable relation builds.

    OIDs detect replacement, not arbitrary in-place edits. The runbook requires
    no concurrent source writers, as do the earlier snapshot builders.
    """
    database_oid = conn.execute('SELECT oid FROM pg_database WHERE datname=current_database()').fetchone()[0]
    names = [f'{schema}.{name}' for name in datasets.TABLES]
    names += [f"{part['feature_schema']}.history_ratings" for part in parts.values()]
    relations = {name:conn.execute('SELECT %s::regclass::oid',(name,)).fetchone()[0] for name in names}
    contexts = {split:conn.execute(sql.SQL('SELECT to_jsonb(c) FROM {}.snapshot_context c').format(
        sql.Identifier(part['feature_schema']))).fetchone()[0] for split,part in parts.items()}
    return {'database':conn.info.dbname,'database_oid':database_oid,'host':conn.info.host,
            'port':conn.info.port,'relations':relations,'snapshot_contexts':contexts}


def validate_config(config):
    datasets.validate_schema(config['dataset_schema'])
    if config['ks'] != [10, 20] or config['selection_metric'] != 'ndcg@20':
        raise ValueError('Version one requires the frozen K and selection metric')
    for name in ['evaluation_batch_size', 'torch_threads', 'reference_items', 'mf_epochs', 'mf_batch_size', 'bootstrap_replicates']:
        if type(config[name]) is not int or config[name] < 1:
            raise ValueError(f'{name} must be a positive integer')
    if type(config['seed']) is not int or config['seed'] < 0:
        raise ValueError('Seed must be nonnegative')
    for name in ['cosine_neighbors', 'mf_dimensions']:
        if not config[name] or any(type(n) is not int or n < 1 for n in config[name]):
            raise ValueError(f'{name} must contain positive integers')
        if len(set(config[name])) != len(config[name]):
            raise ValueError(f'{name} must be unique')
    if max(config['cosine_neighbors']) > config['reference_items']:
        raise ValueError('Neighbors cannot exceed reference items')
    weights = config['cosine_weights'] + [config['mf_weight']]
    if not config['cosine_weights'] or any(type(w) not in (int, float) or not 0 <= w <= 1 for w in weights):
        raise ValueError('Mixture weights must be in [0,1]')
    if len(set(config['cosine_weights'])) != len(config['cosine_weights']):
        raise ValueError('Cosine weights must be unique')
    if not np.isfinite(config['mf_learning_rate']) or config['mf_learning_rate'] <= 0:
        raise ValueError('Learning rate must be finite and positive')
    if not np.isfinite(config['mf_weight_decay']) or config['mf_weight_decay'] < 0:
        raise ValueError('Weight decay must be finite and nonnegative')


def query(name, schema, feature_schema=None):
    return sql.SQL((SQL_DIR / name).read_text()).format(
        dataset_schema=sql.Identifier(schema),
        feature_schema=sql.Identifier(feature_schema or 'unused'))


def check_protocol(conn, schema):
    config = json.loads((ROOT / 'configs/temporal_protocol.json').read_text())
    expected = datasets.validate_protocol(config)
    rows = conn.execute(sql.SQL('SELECT split,feature_schema,cutoff_epoch,label_end_epoch,positive_threshold,minimum_history FROM {}.partition_metadata').format(sql.Identifier(schema))).fetchall()
    actual = {row[0]: row[1:] for row in rows}
    for part in expected:
        if actual.get(part['split']) != (part['feature_schema'],part['cutoff'],part['label_end'],part['positive_threshold'],part['minimum_history']):
            raise ValueError('Dataset metadata differs from the frozen temporal protocol')
        context = conn.execute(sql.SQL('SELECT cutoff_epoch,MAX(max_history_timestamp) OVER () FROM {}.snapshot_context').format(sql.Identifier(part['feature_schema']))).fetchone()
        if context[0] != part['cutoff'] or context[1] >= part['cutoff']:
            raise ValueError('Feature history violates its cutoff')
    if len(actual) != 3:
        raise ValueError('Unexpected partitions')
    return {part['split']:part for part in expected}


def stream_array(conn, statement, parameters=None, columns=2):
    chunks = []
    with conn.cursor(name='baseline_export') as cursor:
        cursor.execute(statement, parameters)
        while rows := cursor.fetchmany(50000):
            chunks.append(np.asarray(rows, dtype=np.int64))
    if not chunks:
        raise ValueError('Fitting export is empty')
    values = np.concatenate(chunks)
    if values.shape[1] != columns:
        raise ValueError('Unexpected fitting export grain')
    return values


@dataclass
class Inputs:
    split: str
    movie_ids: np.ndarray
    positive_counts: np.ndarray
    popularity: np.ndarray
    users: np.ndarray
    seen: list
    positive_history: list
    candidate_counts: np.ndarray
    history_counts: np.ndarray

    def fingerprint(self):
        hasher = hashlib.sha256()
        for values in [self.movie_ids, self.positive_counts, self.users, self.candidate_counts, self.history_counts]:
            hasher.update(np.asarray(values, dtype='<i8').tobytes())
        for seen, positives in zip(self.seen, self.positive_history):
            for values in [seen, positives]:
                hasher.update(np.asarray([len(values)], dtype='<i8').tobytes())
                hasher.update(np.asarray(values, dtype='<i8').tobytes())
        return hasher.hexdigest()


def load_inputs(conn, schema, part):
    params = {'split':part['split'], 'threshold':part['positive_threshold']}
    catalog = conn.execute(query('001_catalog.sql', schema, part['feature_schema']),params).fetchall()
    history = conn.execute(query('002_cohort_history.sql', schema, part['feature_schema']),params).fetchall()
    if not catalog or not history:
        raise ValueError('Evaluation catalog/cohort is empty')
    ids = np.array([row[0] for row in catalog], dtype=np.int64)
    counts = np.array([row[1] for row in catalog], dtype=np.int64)
    seen = [np.array(row[3], dtype=np.int64) for row in history]
    candidates = np.array([row[1] for row in history])
    history_counts = np.array([row[2] for row in history])
    expected_users = conn.execute(sql.SQL('SELECT COUNT(*) FROM {}.ranking_users WHERE split=%s').format(sql.Identifier(schema)),(part['split'],)).fetchone()[0]
    if len(history) != expected_users or any(len(items) != count for items,count in zip(seen,history_counts)):
        raise ValueError('Evaluation history omitted a fixed-cohort user or rating')
    if not np.array_equal(candidates, len(ids) - history_counts):
        raise ValueError('Candidate counts differ from the frozen dataset')
    return Inputs(part['split'], ids, counts, popularity_scores(counts),
                  np.array([row[0] for row in history]),seen,
                  [np.array(row[4], dtype=np.int64) for row in history],candidates,history_counts)


def load_truth(conn, schema, split, inputs):
    rows = conn.execute(query('005_ground_truth.sql',schema), {'split':split}).fetchall()
    truth = {int(u):set(items) for u,items in rows}
    if set(truth) != set(inputs.users):
        raise ValueError('Truth users differ from the fixed evaluation cohort')
    catalog = set(inputs.movie_ids)
    for user,seen in zip(inputs.users,inputs.seen):
        if not truth[int(user)] or not truth[int(user)] <= catalog or truth[int(user)] & set(seen):
            raise ValueError('Truth contains ineligible items')
    return truth


def evaluate(inputs, truth, config, specification, cosine=None, mf=None):
    started = perf_counter()
    family = specification['family']
    predictions = {}
    cf_nonzero = 0
    if family == 'item_cosine':
        weights = cosine.weights_for_catalog(inputs.movie_ids, specification['neighbors'])
        profiles = cosine.profiles(inputs.positive_history)
        anchor_counts = profiles.sum(axis=1)
    for start in range(0, len(inputs.users), config['evaluation_batch_size']):
        end = min(start + config['evaluation_batch_size'], len(inputs.users))
        users = inputs.users[start:end]
        if family == 'popularity':
            scores = np.broadcast_to(inputs.popularity,(end-start,len(inputs.movie_ids)))
        elif family == 'item_cosine':
            personalized = np.asarray(weights @ profiles[start:end].T).T
            personalized /= np.maximum(anchor_counts[start:end,None],1)
            alpha = specification['weight']
            scores = alpha * personalized + (1-alpha) * inputs.popularity[None,:]
        elif family == 'matrix_factorization':
            scores = mf.score(users,inputs.movie_ids,inputs.popularity,specification['weight'])
        else:
            raise ValueError('Unknown model family')
        for offset,user in enumerate(users):
            row = start + offset
            ranked = top_k(scores[offset],inputs.movie_ids,inputs.seen[row],max(config['ks']))
            if len(ranked) != min(max(config['ks']),int(inputs.candidate_counts[row])):
                raise ValueError('Incomplete exhaustive top-K result')
            predictions[int(user)] = ranked
            if family == 'item_cosine':
                candidate_mask = np.ones(len(inputs.movie_ids), dtype=bool)
                indices,known = lookup_ids(inputs.seen[row],inputs.movie_ids)
                candidate_mask[indices[known]] = False
                cf_nonzero += int(np.count_nonzero(personalized[offset,candidate_mask] > 0))
        if start % (config['evaluation_batch_size'] * 32) == 0:
            print(f"{inputs.split} {specification['model_id']}: {end}/{len(inputs.users)} users",flush=True)
    averages = evaluate_rankings(predictions,truth,config['ks'])
    per_user = {str(user):{str(k):asdict(binary_metrics_at_k(predictions[user],truth[user],k))
                          for k in config['ks']} for user in predictions}
    coverage = {}
    if family == 'item_cosine':
        covered = sum(len(set(items) & set(cosine.anchor_ids)) for items in inputs.positive_history)
        total = sum(map(len,inputs.positive_history))
        coverage = {'reference_positive_history_events':covered,'positive_history_events':total,
            'reference_history_fraction':covered/total if total else 0,
            'users_without_reference_positives':int(np.count_nonzero(anchor_counts==0)),
            'nonzero_cf_candidate_scores':cf_nonzero,
            'candidate_scores':int(inputs.candidate_counts.sum()),
            'catalog_items_absent_from_fitted_similarity':int((~lookup_ids(inputs.movie_ids,cosine.item_ids)[1]).sum())}
    if family == 'matrix_factorization':
        known_users = lookup_ids(inputs.users,mf.user_ids)[1]
        known_items = lookup_ids(inputs.movie_ids,mf.item_ids)[1]
        positives = sum(map(len,truth.values()))
        positive_supported = set(mf.positive_item_ids)
        fitted_items = set(mf.item_ids)
        supported = sum(sum(known_users[row] and item in positive_supported for item in truth[int(user)])
                        for row,user in enumerate(inputs.users))
        known_truth = sum(sum(known_users[row] and item in fitted_items for item in truth[int(user)])
                         for row,user in enumerate(inputs.users))
        coverage = {'unknown_users':int((~known_users).sum()),'users':len(inputs.users),
            'unknown_catalog_items':int((~known_items).sum()),'catalog_items':len(inputs.movie_ids),
            'truth_pairs_with_known_user_and_item':int(known_truth),'truth_pairs':positives,
            'truth_pairs_with_known_user_and_positive_supported_item':int(supported)}
    result = {'specification':specification,'metrics':{str(k):asdict(v) for k,v in averages.items()},
        'users':len(inputs.users),'positive_labels':sum(map(len,truth.values())),
        'catalog_movies':len(inputs.movie_ids),'exhaustive_candidate_scores':int(inputs.candidate_counts.sum()),
        'input_sha256':inputs.fingerprint(),'coverage':coverage,'evaluation_seconds':perf_counter()-started,
        'maximum_score_batch_shape':[min(config['evaluation_batch_size'],len(inputs.users)),len(inputs.movie_ids)]}
    return result, per_user


def choose_models(results):
    selected = {}
    for family in sorted({r['specification']['family'] for r in results}):
        candidates = [r for r in results if r['specification']['family']==family]
        best = min(candidates,key=lambda r:(-r['metrics']['20']['ndcg'],-r['metrics']['20']['recall'],r['specification']['model_id']))
        selected[family] = best['specification']
    return selected


def paired_intervals(per_user_results, selected, seed, replicates):
    """User-paired percentile bootstrap versus popularity; descriptive only."""
    baseline_id = selected['popularity']['model_id']
    baseline = per_user_results[baseline_id]
    users = sorted(baseline, key=int)
    intervals = {}
    for family,specification in selected.items():
        if family == 'popularity':
            continue
        current = per_user_results[specification['model_id']]
        if set(current) != set(baseline):
            raise ValueError('Paired bootstrap cohorts must match')
        values = np.array([[current[u]['20'][metric] - baseline[u]['20'][metric]
                            for metric in ('recall','ndcg')] for u in users])
        rng = np.random.default_rng(seed)
        means = []
        for start in range(0,replicates,64):
            indices = rng.integers(0,len(users),size=(min(64,replicates-start),len(users)))
            means.append(values[indices].mean(axis=1))
        distribution = np.concatenate(means)
        limits = np.quantile(distribution,[.025,.975],axis=0)
        intervals[family] = {metric:{'mean_difference':float(values[:,col].mean()),
            'percentile_95_interval':[float(limits[0,col]),float(limits[1,col])]}
            for col,metric in enumerate(('recall','ndcg'))}
    return {'versus':'popularity','k':20,'unit':'paired user','replicates':replicates,
            'seed':seed,'scope':'Conditional on the fixed offline cohort; no causal or all-user inference',
            'differences':intervals}


def check_selection(selection,config):
    if selection['configuration'] != config or selection['code_sha256'] != code_hashes():
        raise ValueError('Code/configuration changed after selection; do not reuse this test protocol')
    if selection['status'] != 'frozen_before_test' or set(selection['selected']) != {'popularity','item_cosine','matrix_factorization'}:
        raise ValueError('Selection is not complete/frozen')
    for name, expected in selection['artifact_sha256'].items():
        if digest(ROOT/name) != expected:
            raise ValueError('Fitted artifact changed after selection')


def run_validation(conn, config, output, artifacts, parts):
    started = perf_counter()
    schema = config['dataset_schema']
    print('Exporting training-only positives for cosine',flush=True)
    positive_pairs = stream_array(conn,query('003_training_positives.sql',schema),{'threshold':parts['train']['positive_threshold']})
    fit_catalog = np.array([row[0] for row in conn.execute(sql.SQL('SELECT DISTINCT movie_id FROM {}.training_observations ORDER BY movie_id').format(sql.Identifier(schema)))])
    print(f'Fitting cosine: {len(positive_pairs)} positive pairs, {len(fit_catalog)} items',flush=True)
    fit_started = perf_counter()
    cosine = ItemCosine.fit(positive_pairs,fit_catalog,config['reference_items'],max(config['cosine_neighbors']))
    cosine.save(artifacts/'cosine.npz')
    fitting = {'item_cosine':{'positive_rows':len(positive_pairs),'catalog_items':len(fit_catalog),
                 'reference_items':len(cosine.anchor_ids),'seconds':perf_counter()-fit_started}}
    del positive_pairs
    print('Exporting supervised training contrasts',flush=True)
    pairs = stream_array(conn,query('004_training_pairs.sql',schema),columns=3)
    inputs = load_inputs(conn,schema,parts['validation'])
    truth = load_truth(conn,schema,'validation',inputs)
    results = []
    specifications = [{'family':'popularity','model_id':'popularity_positive_count'}]
    specifications += [{'family':'item_cosine','model_id':f'cosine_n{n}_w{w:g}', 'neighbors':n,'weight':w}
                       for n in config['cosine_neighbors'] for w in config['cosine_weights']]
    for specification in specifications:
        result,per_user = evaluate(inputs,truth,config,specification,cosine=cosine)
        results.append(result)
        write_new(artifacts/f"validation_{specification['model_id']}_users.json",per_user)
        print(json.dumps(result['metrics']),flush=True)
    for dimensions in config['mf_dimensions']:
        model_id = f'mf_d{dimensions}'
        fit_started = perf_counter()
        mf,losses = FittedMF.fit(pairs,dimensions,config)
        mf.save(artifacts/f'{model_id}.npz')
        fitting[model_id] = {'rows':len(pairs),'positive_rows':int(pairs[:,2].sum()),'users':len(mf.user_ids),
            'items':len(mf.item_ids),'positive_supported_items':len(mf.positive_item_ids),
            'contrast_bce_by_epoch':losses,'seconds':perf_counter()-fit_started}
        specification = {'family':'matrix_factorization','model_id':model_id,'dimensions':dimensions,'weight':config['mf_weight']}
        result,per_user = evaluate(inputs,truth,config,specification,mf=mf)
        results.append(result)
        write_new(artifacts/f'validation_{model_id}_users.json',per_user)
        print(json.dumps(result['metrics']),flush=True)
    selected = choose_models(results)
    artifact_hashes = {str(path.relative_to(ROOT)):digest(path) for path in sorted(artifacts.glob('*.npz'))}
    report = {'status':'completed','phase':'validation','configuration':config,'code_sha256':code_hashes(),
        'completed_at_utc':timestamp(),'seconds':perf_counter()-started,'fitting':fitting,'results':results,
        'environment':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,
                       'torch':torch.__version__,'postgresql':conn.execute('SHOW server_version').fetchone()[0]},
        'source_identity':source_identity(conn,schema,parts),
        'scope':'Exhaustive historical-catalog warm-history observed-positive ranking; no test scores'}
    write_new(output/'validation.json',report)
    selection = {'status':'frozen_before_test','frozen_at_utc':timestamp(),'configuration':config,
        'code_sha256':code_hashes(),'artifact_sha256':artifact_hashes,'selected':selected,
        'validation_report_sha256':digest(output/'validation.json'),
        'source_identity':report['source_identity'],
        'selection_rule':'Maximum validation NDCG@20, then Recall@20, then model_id ascending'}
    write_new(output/'selection.json',selection)
    print('Selection frozen before any test truth access',flush=True)


def run_test(conn, config, output, parts):
    selection_path = output/'selection.json'
    selection = json.loads(selection_path.read_text())
    check_selection(selection,config)
    if digest(output/'validation.json') != selection['validation_report_sha256']:
        raise ValueError('Validation report changed after selection')
    validation = json.loads((output/'validation.json').read_text())
    if selection['selected'] != choose_models(validation['results']):
        raise ValueError('Frozen specifications differ from the recorded validation winners')
    if source_identity(conn,config['dataset_schema'],parts) != selection['source_identity']:
        raise ValueError('Database or frozen dataset lineage changed between phases')
    write_new(output/'test_started.json',{'selection_sha256':digest(selection_path),
        'started_at_utc':timestamp(),'policy':'One frozen test attempt; no test-driven reselection'})
    artifacts = ROOT/next(name for name in selection['artifact_sha256'] if name.endswith('cosine.npz'))
    cosine = ItemCosine.load(artifacts)
    started = perf_counter()
    inputs = load_inputs(conn,config['dataset_schema'],parts['test'])
    # This is the first test-truth access in the entire experiment workflow.
    truth_loaded_at = timestamp()
    truth = load_truth(conn,config['dataset_schema'],'test',inputs)
    results = []
    all_per_user = {}
    for family,specification in selection['selected'].items():
        mf = FittedMF.load(artifacts.parent/f"{specification['model_id']}.npz") if family=='matrix_factorization' else None
        result,per_user = evaluate(inputs,truth,config,specification,cosine=cosine,mf=mf)
        results.append(result)
        all_per_user[specification['model_id']] = per_user
        write_new(artifacts.parent/f"test_{specification['model_id']}_users.json",per_user)
        print(json.dumps(result['metrics']),flush=True)
    check_selection(selection,config)
    write_new(output/'test.json',{'status':'completed','phase':'test','configuration':config,'results':results,
        'selection_sha256':digest(selection_path),'selection_frozen_at_utc':selection['frozen_at_utc'],
        'test_truth_loaded_at_utc':truth_loaded_at,'completed_at_utc':timestamp(),'seconds':perf_counter()-started,
        'learned_artifacts_unchanged':True,'code_sha256':code_hashes(),
        'paired_user_bootstrap':paired_intervals(all_per_user,selection['selected'],config['seed'],config['bootstrap_replicates']),
        'scope':'Only selected configurations; frozen weights with deterministic historical inputs refreshed'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['validate','test'])
    parser.add_argument('--database',default='movielens_full')
    parser.add_argument('--config',type=Path,default=ROOT/'configs/baselines.json')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    validate_config(config)
    output = args.output.resolve()
    if args.phase=='validate':
        output.mkdir(parents=True,exist_ok=False)
        artifacts = ROOT/'artifacts/baselines'/output.name
        artifacts.mkdir(parents=True,exist_ok=False)
    elif (output/'test_started.json').exists() or (output/'test.json').exists():
        raise ValueError('Test was already attempted; do not silently rerun test selection')
    # One read-only source snapshot per phase; learned state is written only to
    # ignored local artifact files. No database table is created or modified.
    try:
        with psycopg.connect(**connection_options(args.database),autocommit=True) as conn:
            with conn.transaction():
                conn.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY')
                conn.execute("SET LOCAL work_mem='64MB'")
                conn.execute('SET LOCAL max_parallel_workers_per_gather=0')
                parts = check_protocol(conn,config['dataset_schema'])
                if args.phase=='validate':
                    run_validation(conn,config,output,artifacts,parts)
                else:
                    run_test(conn,config,output,parts)
    except Exception as exc:
        failure = output/f'{args.phase}_failure.json'
        if not failure.exists():
            write_new(failure,{'status':'failed','phase':args.phase,'error_type':type(exc).__name__,
                              'error':str(exc),'failed_at_utc':timestamp()})
        raise


if __name__=='__main__':
    main()

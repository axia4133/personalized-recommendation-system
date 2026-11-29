"""Export frozen inference vectors and history; never load held-out targets."""

import argparse
from contextlib import contextmanager
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import shutil
import os
from time import perf_counter
from uuid import uuid4

import numpy as np
import psycopg
from psycopg import sql
from psycopg.pq import TransactionStatus
import torch

from src.evaluation import run_baselines as base
from src.evaluation import run_research as research
from src.evaluation import run_two_tower as tower
from src.features.build_sql_features import validate_schema
from src.models.research_tower import ResearchTower
from src.serving.bundle import Bundle,FILES,file_sha256

ROOT=Path(__file__).resolve().parents[2]
SQL_DIR=ROOT/'sql/serving'


def validate_config(config):
    validate_schema(config['feature_schema'])
    date=datetime.fromisoformat(config['as_of_utc'])
    if date.tzinfo is None or date.utcoffset().total_seconds()!=0:
        raise ValueError('Serving snapshot time must explicitly use UTC')
    for name in ['minimum_history','encoding_batch_size','export_fetch_size','maximum_k']:
        if type(config[name]) is not int or config[name]<1:
            raise ValueError(f'{name} must be a positive integer')
    if config['minimum_history']!=5 or config['maximum_k']!=100 or config['retrieval']!='exact_inner_product':
        raise ValueError('Serving eligibility, K bound, and exact score contract are fixed')


def query(name,schema):
    return sql.SQL((SQL_DIR/name).read_text()).format(feature_schema=sql.Identifier(schema))


@contextmanager
def export_transaction(conn):
    if not conn.autocommit:
        raise ValueError('Export requires an autocommit connection with an explicit read-only snapshot')
    outer=conn.info.transaction_status==TransactionStatus.IDLE
    with conn.transaction():
        if outer:
            conn.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY')
        elif (conn.execute('SHOW transaction_read_only').fetchone()[0]!='on'
              or conn.execute('SHOW transaction_isolation').fetchone()[0]!='repeatable read'):
            raise ValueError('Parent export transaction must be repeatable-read/read-only')
        conn.execute("SET LOCAL work_mem='64MB'");conn.execute('SET LOCAL max_parallel_workers_per_gather=0')
        yield


def publish_bundle(staging,output):
    """Reserve a version exclusively; the atomic manifest link commits it.

    The directory may be visible briefly without a manifest. Loaders fail
    closed until that final link exists; existing paths are never replaced.
    File hard links stay on the same filesystem and avoid copying large arrays.
    """
    output.mkdir(exist_ok=False)
    try:
        for name in sorted(FILES):os.link(staging/name,output/name)
        os.link(staging/'manifest.json',output/'manifest.json')
    except Exception:
        shutil.rmtree(output,ignore_errors=True)
        raise
    shutil.rmtree(staging)


def write_seen(conn,schema,user_ids,movie_ids,counts,path,fetch_size):
    if len(movie_ids)>np.iinfo(np.int32).max:
        raise ValueError('Catalog exceeds int32 seen-index capacity')
    pointers=np.concatenate((np.array([0],dtype=np.int64),np.cumsum(counts,dtype=np.int64)))
    values=np.lib.format.open_memmap(path,mode='w+',dtype='int32',shape=(int(pointers[-1]),))
    offset=0;previous=None
    try:
        with conn.cursor(name='serving_seen_export') as cursor:
            cursor.execute(query('003_seen.sql',schema))
            while rows:=cursor.fetchmany(fetch_size):
                batch=np.asarray(rows,dtype=np.int64)
                stop=offset+len(batch)
                if stop>len(values):raise ValueError('History export exceeds source counts')
                ui=np.searchsorted(user_ids,batch[:,0]);mi=np.searchsorted(movie_ids,batch[:,1])
                if np.any(ui>=len(user_ids)) or np.any(mi>=len(movie_ids)):
                    raise ValueError('History references an entity absent from the snapshot')
                if not np.array_equal(user_ids[ui],batch[:,0]) or not np.array_equal(movie_ids[mi],batch[:,1]):
                    raise ValueError('History IDs do not match the exported entity maps')
                expected=np.searchsorted(pointers,np.arange(offset,stop,dtype=np.int64),side='right')-1
                if not np.array_equal(ui,expected):raise ValueError('History order/counts disagree with user prefix sums')
                if previous is not None and tuple(batch[0])<=previous:
                    raise ValueError('History stream is not strictly sorted')
                if np.any((batch[1:,0]<batch[:-1,0])|((batch[1:,0]==batch[:-1,0])&(batch[1:,1]<=batch[:-1,1]))):
                    raise ValueError('History stream contains duplicate or unordered pairs')
                values[offset:stop]=mi.astype(np.int32);offset=stop;previous=tuple(batch[-1])
        if offset!=len(values):raise ValueError('History export omitted source rows')
        values.flush()
    finally:
        values._mmap.close()
    return pointers


def encode_to_file(conn,schema,ids,kind,fitted,path,batch_size):
    vectors=np.lib.format.open_memmap(path,mode='w+',dtype='float32',shape=(len(ids),fitted.dimensions))
    feature_digest=hashlib.sha256()
    known=0
    try:
        for start in range(0,len(ids),batch_size):
            stop=min(start+batch_size,len(ids))
            rows=tower.load_features(conn,schema,ids[start:stop],kind)
            encoded,support=fitted.encode(rows,kind,batch_size=batch_size)
            vectors[start:stop]=encoded;known+=int(support.sum())
            feature_digest.update(tower.features_hash(rows).encode())
            if start%(batch_size*16)==0:
                print(f'Encoding {kind}: {stop}/{len(ids)}',flush=True)
        vectors.flush()
    finally:
        vectors._mmap.close()
    return {'source_feature_batches_sha256':feature_digest.hexdigest(),'known_training_ids':known,
            'hash_rule':f'SHA256 of ordered per-batch feature hashes; batch_size={batch_size}'}


def export_bundle(conn,config,output,selection,checkpoint):
    """Use one read-only snapshot; publish only a fully checked bundle directory."""
    validate_config(config)
    selected_path=selection['model_paths']['two_tower']
    checkpoint_hash=file_sha256(checkpoint)
    if checkpoint_hash!=selection['artifact_sha256'][selected_path]:
        raise ValueError('Selected checkpoint bytes differ from the frozen record')
    if json.loads((ROOT/config['selection']).read_text())!=selection:
        raise ValueError('Selection object differs from its recorded file')
    if (config['feature_schema']!=selection['configuration']['holdout_feature_schema']
            or config['as_of_utc']!=selection['configuration']['cutoff_utc']):
        raise ValueError('Serving must use the frozen inference snapshot and date')
    snapshot_audit_path=(ROOT/config['selection']).parent/'holdout_dataset.json'
    snapshot_audit=json.loads(snapshot_audit_path.read_text())
    output=Path(output)
    if output.exists():raise FileExistsError('Versioned bundle already exists')
    output.parent.mkdir(parents=True,exist_ok=True)
    temporary=output.parent/f'.{output.name}.{uuid4().hex}.tmp'
    temporary.mkdir()
    started=perf_counter()
    try:
        fitted=ResearchTower.load(checkpoint)
        if (fitted.config.get('ablation')!=selection['selected']['ablation'] or fitted.config['seed']!=selection['selected']['seed']
                or fitted.dimensions!=selection['selected']['dimensions']):
            raise ValueError('Checkpoint configuration differs from the frozen selection')
        torch.set_num_threads(fitted.config['torch_threads'])
        schema=config['feature_schema'];cutoff=int(datetime.fromisoformat(config['as_of_utc']).timestamp())
        with export_transaction(conn):
            context=conn.execute(sql.SQL('SELECT to_jsonb(c) FROM {}.snapshot_context c').format(sql.Identifier(schema))).fetchone()[0]
            if context['cutoff_epoch']!=cutoff or context['max_history_timestamp']>=cutoff:
                raise ValueError('Feature snapshot has a different or invalid cutoff')
            if context!=snapshot_audit['feature_snapshot']['context']:
                raise ValueError('Inference snapshot context differs from the recorded research build')
            source_relations={name:conn.execute('SELECT %s::regclass::oid',(f'{schema}.{name}',)).fetchone()[0]
                              for name in ['history_ratings','user_features','movie_features','user_genre_features',
                                           'movie_genres','user_history_features','snapshot_context']}
            if any(source_relations[name]!=oid for name,oid in snapshot_audit['feature_snapshot']['relation_oids'].items()):
                raise ValueError('Inference snapshot relations were replaced')
            users=conn.execute(query('001_users.sql',schema)).fetchall()
            movies=conn.execute(query('002_movies.sql',schema)).fetchall()
            user_ids=np.array([row[0] for row in users],dtype=np.int64)
            counts=np.array([row[1] for row in users],dtype=np.int64)
            movie_ids=np.array([row[0] for row in movies],dtype=np.int64)
            if len(user_ids)==0:
                raise ValueError('Empty source snapshot')
            if len(movies)==0 or int(counts.sum())!=context['history_rows']:
                raise ValueError('Source metadata counts do not reconcile')
            np.save(temporary/'user_ids.npy',user_ids,allow_pickle=False)
            np.save(temporary/'movie_ids.npy',movie_ids,allow_pickle=False)
            np.save(temporary/'history_counts.npy',counts,allow_pickle=False)
            movie_records=[{'movie_id':int(mid),'title':title} for mid,title in movies]
            (temporary/'movies.json').write_text(json.dumps(movie_records,ensure_ascii=False),encoding='utf-8')
            user_stats=encode_to_file(conn,schema,user_ids,'user',fitted,temporary/'user_vectors.npy',config['encoding_batch_size'])
            item_stats=encode_to_file(conn,schema,movie_ids,'item',fitted,temporary/'item_vectors.npy',config['encoding_batch_size'])
            print('Streaming complete pre-cutoff seen history',flush=True)
            pointers=write_seen(conn,schema,user_ids,movie_ids,counts,temporary/'seen_indices.npy',config['export_fetch_size'])
            np.save(temporary/'seen_indptr.npy',pointers,allow_pickle=False)
            source_features=conn.execute(sql.SQL('SELECT COUNT(*) FROM {}.movie_features').format(sql.Identifier(schema))).fetchone()[0]
            if source_features!=len(movie_ids):raise ValueError('Display metadata omitted historical movies')
        manifest={'format_version':1,'status':'complete','model_id':selection['selected']['model_id'],
            'as_of_utc':config['as_of_utc'],'cutoff_epoch':cutoff,'dimensions':fitted.dimensions,
            'intercept':float(fitted.model.intercept),'score_rule':'dot/sqrt(dimensions)+intercept',
            'serving_score_precision':'float64 accumulation of unchanged float32 vectors',
            'minimum_history':config['minimum_history'],'maximum_k':config['maximum_k'],
            'users':len(user_ids),'supported_users':int(np.count_nonzero(counts>=config['minimum_history'])),
            'catalog_movies':len(movie_ids),'history_rows':int(counts.sum()),
            'files':{name:file_sha256(temporary/name) for name in sorted(FILES)},
            'selection_sha256':file_sha256(ROOT/config['selection']),
            'checkpoint_sha256':checkpoint_hash,'feature_schema':schema,'snapshot_context':context,
            'source_relation_oids':source_relations,'frozen_model_code_sha256':selection['code_sha256'],
            'snapshot_audit_sha256':file_sha256(snapshot_audit_path),
            'feature_exports':{'user':user_stats,'item':item_stats},
            'export_code_sha256':{str(path.relative_to(ROOT)):file_sha256(path) for path in [
                ROOT/'src/serving/export_bundle.py',ROOT/'src/serving/bundle.py',ROOT/'src/serving/retrieval.py',*sorted(SQL_DIR.glob('*.sql'))]},
            'created_at_utc':datetime.now(timezone.utc).isoformat(),
            'metadata_policy':'Static unversioned genres/model inputs and display titles; historical revisions unavailable',
            'scope':'All historical users, never selected by future targets; fixed snapshot, no live updates'}
        (temporary/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        checked=Bundle.load(temporary);checked.close()
        publish_bundle(temporary,output)
        return {'status':'completed','configuration':config,'manifest':manifest,'manifest_sha256':file_sha256(output/'manifest.json'),
                'bundle_bytes':sum(path.stat().st_size for path in output.iterdir()),'seconds':perf_counter()-started,
                'heldout_targets_read':False,'model_refitted':False}
    except Exception:
        shutil.rmtree(temporary,ignore_errors=True)
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--database',default='movielens_full')
    parser.add_argument('--config',type=Path,default=ROOT/'configs/serving.json')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args();config=json.loads(args.config.read_text());validate_config(config)
    if args.report.exists():raise FileExistsError('Export report already exists')
    selection_path=ROOT/config['selection'];selection=json.loads(selection_path.read_text())
    checkpoint=ROOT/selection['model_paths']['two_tower']
    if file_sha256(checkpoint)!=selection['artifact_sha256'][selection['model_paths']['two_tower']]:
        raise ValueError('Frozen selected weights changed')
    confirmation=json.loads((selection_path.parent/'confirmation.json').read_text())
    if confirmation['status']!='completed' or confirmation['selection_sha256']!=file_sha256(selection_path):
        raise ValueError('Selection is not linked to completed research evidence')
    output=args.output or ROOT/config['default_bundle']
    try:
        with psycopg.connect(**base.connection_options(args.database),autocommit=True) as conn:
            with export_transaction(conn):
                parts=base.check_protocol(conn,selection['configuration']['dataset_schema'])
                research.verify_freeze(conn,selection['configuration'],selection_path.parent,parts)
                report=export_bundle(conn,config,output,selection,checkpoint)
        base.write_new(args.report,report)
        print(json.dumps({key:report[key] for key in ['status','bundle_bytes','seconds']},indent=2))
    except Exception as exc:
        if not args.report.exists():base.write_new(args.report,{'status':'failed','error_type':type(exc).__name__})
        raise


if __name__=='__main__':
    main()

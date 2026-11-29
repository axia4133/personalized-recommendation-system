"""Read-only label-free inference export and frozen score/history parity."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.evaluation import run_baselines as base
from src.evaluation import run_two_tower as tower
from src.models.research_tower import ResearchTower
from src.models.two_tower import train_epochs,embedding_indices
from src.serving import export_bundle as exporter
from src.serving.bundle import Bundle,file_sha256
from src.serving.retrieval import Recommender
from src.serving.api import create_app
from test_temporal_datasets import database,build


def prepared(database,tmp_path,monkeypatch):
    build(database)
    conn,_=database
    pairs=np.array(conn.execute('SELECT user_id,movie_id,target_label FROM datasets_test.training_examples ORDER BY user_id,movie_id').fetchall())
    users=tower.load_features(conn,'features_training',np.unique(pairs[:,0]),'user')
    items=tower.load_features(conn,'features_training',np.unique(pairs[:,1]),'item')
    cfg=json.loads((exporter.ROOT/'configs/two_tower.json').read_text())
    cfg.update(seed=42,ablation='no_ids',epochs=1,validation_epochs=[1],hidden_dimensions=8,torch_threads=1,batch_size=4)
    fitted=ResearchTower.initialize(pairs,users,items,cfg,4)
    train_epochs(fitted,pairs,users,items,lambda *args:None)
    path=tmp_path/'frozen.npz';fitted.save(path)
    serving=json.loads((exporter.ROOT/'configs/serving.json').read_text())
    serving.update(selection='selection.json',feature_schema='features_validation',as_of_utc='2020-01-01T00:00:00+00:00',
                   encoding_batch_size=2,export_fetch_size=3)
    selection={'selected':{'ablation':'no_ids','seed':42,'model_id':'no_ids_seed42','dimensions':4},
               'model_paths':{'two_tower':'frozen.npz'},'artifact_sha256':{'frozen.npz':file_sha256(path)},
               'configuration':{'holdout_feature_schema':'features_validation','cutoff_utc':serving['as_of_utc']},'code_sha256':{'synthetic':'one'}}
    (tmp_path/'selection.json').write_text(json.dumps(selection))
    snapshot_context=conn.execute('SELECT to_jsonb(c) FROM features_validation.snapshot_context c').fetchone()[0]
    relation_oids={name:conn.execute('SELECT %s::regclass::oid',(f'features_validation.{name}',)).fetchone()[0]
                   for name in ['snapshot_context','history_ratings','user_features','movie_features']}
    (tmp_path/'holdout_dataset.json').write_text(json.dumps({'feature_snapshot':{'context':snapshot_context,'relation_oids':relation_oids}}))
    monkeypatch.setattr(exporter,'ROOT',tmp_path)
    # Code provenance must point to actual source, while all artifact writes stay temporary.
    original_hash=exporter.file_sha256
    real_root=Path(__file__).resolve().parents[1]
    def provenance_hash(path):
        path=Path(path)
        if not path.exists() and path.is_relative_to(tmp_path) and path.relative_to(tmp_path).parts[0]=='src':
            return original_hash(real_root/path.relative_to(tmp_path))
        return original_hash(path)
    monkeypatch.setattr(exporter,'file_sha256',provenance_hash)
    # SQL files are real source paths, so temporary-ROOT provenance needs relative names.
    monkeypatch.setattr(exporter,'SQL_DIR',tmp_path/'sql/serving')
    exporter.SQL_DIR.mkdir(parents=True)
    for source in (real_root/'sql/serving').glob('*.sql'):
        (exporter.SQL_DIR/source.name).write_bytes(source.read_bytes())
    return conn,serving,selection,path,fitted


def test_export_all_users_without_outcome_conditioning_is_atomic_and_read_only(database,tmp_path,monkeypatch):
    conn,cfg,selection,path,fitted=prepared(database,tmp_path,monkeypatch)
    before=conn.execute('SELECT COUNT(*),SUM(rating),SUM(rating_timestamp) FROM public.ratings').fetchone()
    monkeypatch.setattr(base,'load_truth',lambda *args:pytest.fail('Export must not load future targets'))
    report=exporter.export_bundle(conn,cfg,tmp_path/'bundle',selection,path)
    assert report['status']=='completed' and not report['heldout_targets_read'] and not report['model_refitted']
    assert not list(tmp_path.glob('.bundle.*.tmp'))
    bundle=Bundle.load(tmp_path/'bundle');service=Recommender(bundle)
    source=conn.execute('SELECT user_id,rating_count FROM features_validation.user_features ORDER BY user_id').fetchall()
    assert bundle.user_ids.tolist()==[row[0] for row in source]
    assert bundle.history_counts.tolist()==[row[1] for row in source]
    assert 50 in bundle.user_ids  # No eligible future positive: still exported.
    for row,user in enumerate(bundle.user_ids):
        history=[x[0] for x in conn.execute('SELECT movie_id FROM features_validation.history_ratings WHERE user_id=%s ORDER BY movie_id',(int(user),))]
        assert bundle.movie_ids[bundle.seen(row)].tolist()==history
    item_rows=tower.load_features(conn,'features_validation',bundle.movie_ids,'item')
    raw_items,_=fitted.encode(item_rows,'item',batch_size=2)
    np.testing.assert_allclose(bundle.item_vectors,raw_items,rtol=1e-6,atol=1e-7)
    for user in bundle.supported_users:
        row=service.user_row(int(user))
        u=tower.load_features(conn,'features_validation',np.array([user]),'user')
        uv,_=fitted.encode(u,'user')
        expected=uv[0]@raw_items.T/float(np.sqrt(fitted.dimensions))+float(fitted.model.intercept)
        np.testing.assert_allclose(service.scores(row),expected,rtol=1e-5,atol=1e-5)
    with TestClient(create_app(tmp_path/'bundle')) as client:
        assert client.get('/health').json()['supported_users']==len(bundle.supported_users)
        response=client.get('/recommendations/50?k=20')
        assert response.status_code==200
        seen=set(bundle.movie_ids[bundle.seen(service.user_row(50))])
        assert not {row['movie_id'] for row in response.json()['recommendations']} & seen
    bundle.close()
    assert before==conn.execute('SELECT COUNT(*),SUM(rating),SUM(rating_timestamp) FROM public.ratings').fetchone()
    with pytest.raises(FileExistsError):exporter.export_bundle(conn,cfg,tmp_path/'bundle',selection,path)


def test_export_refuses_changed_checkpoint_selection_and_date(database,tmp_path,monkeypatch):
    conn,cfg,selection,path,_=prepared(database,tmp_path,monkeypatch)
    changed=copy.deepcopy(selection);changed['artifact_sha256']['frozen.npz']='wrong'
    with pytest.raises(ValueError,match='checkpoint bytes'):
        exporter.export_bundle(conn,cfg,tmp_path/'bad',changed,path)
    changed=copy.deepcopy(cfg);changed['as_of_utc']='2021-01-01T00:00:00+00:00'
    with pytest.raises(ValueError,match='frozen inference'):
        exporter.export_bundle(conn,changed,tmp_path/'bad',selection,path)
    assert not (tmp_path/'bad').exists()


def test_failed_export_never_publishes_a_partial_bundle(database,tmp_path,monkeypatch):
    conn,cfg,selection,path,_=prepared(database,tmp_path,monkeypatch)
    monkeypatch.setattr(exporter,'write_seen',lambda *args:(_ for _ in ()).throw(ValueError('Simulated history failure')))
    with pytest.raises(ValueError,match='Simulated'):
        exporter.export_bundle(conn,cfg,tmp_path/'bundle',selection,path)
    assert not (tmp_path/'bundle').exists()
    assert not list(tmp_path.glob('.bundle.*.tmp'))


def test_seen_stream_rejects_user_count_mismatch(database,tmp_path,monkeypatch):
    conn,cfg,selection,path,_=prepared(database,tmp_path,monkeypatch)
    ids=np.array([1,2,3,9,50],dtype=np.int64)
    movies=np.arange(1,14,dtype=np.int64)
    with conn.transaction(),pytest.raises(ValueError,match='counts|exceeds'):
        exporter.write_seen(conn,'features_validation',ids,movies,np.ones(len(ids),dtype=np.int64),tmp_path/'bad.npy',3)


def test_exclusive_manifest_publication_never_replaces_even_an_empty_destination(tmp_path):
    staging=tmp_path/'staging';staging.mkdir()
    output=tmp_path/'exists';output.mkdir()
    with pytest.raises(FileExistsError):exporter.publish_bundle(staging,output)
    assert output.is_dir() and not list(output.iterdir()) and staging.exists()


def test_export_reuses_one_read_only_snapshot_and_rejects_wrong_parent(database,tmp_path,monkeypatch):
    conn,cfg,selection,path,_=prepared(database,tmp_path,monkeypatch)
    with exporter.export_transaction(conn):
        snapshot=conn.execute('SELECT txid_current_snapshot()::text').fetchone()[0]
        report=exporter.export_bundle(conn,cfg,tmp_path/'bundle',selection,path)
        assert conn.execute('SELECT txid_current_snapshot()::text').fetchone()[0]==snapshot
        assert conn.execute('SHOW transaction_read_only').fetchone()[0]=='on'
    assert report['status']=='completed'
    with conn.transaction(),pytest.raises(ValueError,match='Parent export transaction'):
        with exporter.export_transaction(conn):pass

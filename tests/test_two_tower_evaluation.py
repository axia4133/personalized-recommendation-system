"""Cutoff-bound feature exports and development-only experiment integration."""

import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from src.data import build_temporal_datasets as datasets
from src.evaluation import run_two_tower as runner
from src.evaluation import run_baselines as baseline
from src.evaluation.summarize_two_tower import summarize
from src.models.two_tower import FittedTwoTower
from test_temporal_datasets import database,build,protocol


def config():
    return json.loads((runner.ROOT/'configs/two_tower.json').read_text())


@pytest.mark.parametrize('key,value',[
    ('evaluation_split','test'),('evaluation_policy','confirmatory_test'),
    ('genre_metadata_policy','historically_certified'),('ks',[5,20]),
    ('epochs',0),('batch_size',True),('dropout',1),('id_dropout',-1),
    ('learning_rate',float('nan')),('gradient_clip_norm',0),
    ('dimensions',[32,32]),('validation_epochs',[1,6]),('seed',-1),
])
def test_configuration_rejects_invalid_or_test_scoring_settings(key,value):
    cfg=config(); cfg[key]=value
    with pytest.raises(ValueError):
        runner.validate_config(cfg)


def test_holdout_reservation_and_contract_are_enforced():
    cfg=config(); runner.validate_config(cfg)
    cfg['reserved_confirmatory_holdout']['status']='already_scored'
    with pytest.raises(ValueError,match='reserved'):
        runner.validate_config(cfg)


def test_truth_fingerprint_changes_with_targets_not_mapping_order():
    assert runner.truth_hash({2:{4,3},1:{2}})==runner.truth_hash({1:{2},2:{3,4}})
    assert runner.truth_hash({1:{2},2:{3,4}})!=runner.truth_hash({1:{3},2:{2,4}})


def test_evaluation_cannot_score_old_test_or_future_holdout():
    for split in ['test','2022']:
        with pytest.raises(ValueError,match='test split'):
            runner.evaluate(None,SimpleNamespace(split=split),None,None,None,None)


def test_checkpoint_selection_uses_ndcg_then_recall_then_model_id():
    def row(name,n,r):
        return {'model_id':name,'metrics':{'20':{'ndcg':n,'recall':r}}}
    selected=runner.choose_checkpoint([row('z',.2,.9),row('b',.3,.4),row('a',.3,.4),row('c',.3,.3)])
    assert selected['model_id']=='a'


def test_sql_feature_counts_and_future_source_invariance(database):
    build(database)
    conn,_=database
    users=runner.load_features(conn,'features_training',np.array([1,2]),'user')
    later=runner.load_features(conn,'features_validation',np.array([1,2]),'user')
    assert users.numeric.shape==(2,7)
    assert users.numeric[0,0]==pytest.approx(np.log1p(2))
    assert users.numeric[0,1]==3.5
    assert users.numeric[0,2]==.5
    assert later.numeric[0,0]==pytest.approx(np.log1p(5))
    items=runner.load_features(conn,'features_training',np.array([1,2,3]),'item')
    assert items.numeric.shape==(3,8)
    assert items.genres==[['Action'],['Action'],['Action']]
    digest=runner.features_hash(users)
    conn.execute('UPDATE public.ratings SET rating=0.5 WHERE rating_timestamp >= 1577836800')
    assert runner.features_hash(runner.load_features(conn,'features_training',np.array([1,2]),'user'))==digest
    assert runner.features_hash(runner.load_features(conn,'features_validation',np.array([1,2]),'user'))==runner.features_hash(later)
    with pytest.raises(ValueError,match='absent'):
        runner.load_features(conn,'features_training',np.array([999]),'user')
    with pytest.raises(ValueError,match='sorted'):
        runner.load_features(conn,'features_training',np.array([2,1]),'user')


def test_replayed_reference_must_match_old_metrics_even_when_old_input_hash_matches(tmp_path,monkeypatch):
    report={'configuration':{'ks':[10,20]},'results':[{'specification':{'family':'popularity','model_id':'p'},
            'input_sha256':'same','metrics':{'20':{'ndcg':.1}}}]}
    path=tmp_path/'validation.json'; path.write_text(json.dumps(report))
    selection={'artifact_sha256':{'cosine.npz':'irrelevant'},'selected':{'popularity':report['results'][0]['specification']},
               'source_identity':{},'validation_report_sha256':baseline.digest(path)}
    (tmp_path/'selection.json').write_text(json.dumps(selection))
    monkeypatch.setattr(runner,'ROOT',tmp_path)
    monkeypatch.setattr(baseline,'check_selection',lambda *args:None)
    monkeypatch.setattr(baseline,'choose_models',lambda *args:selection['selected'])
    monkeypatch.setattr(baseline,'source_identity',lambda *args:{})
    monkeypatch.setattr(runner.ItemCosine,'load',lambda *args:object())
    monkeypatch.setattr(baseline,'evaluate',lambda *args,**kwargs:({'metrics':{'20':{'ndcg':.2}}},{}))
    inputs=SimpleNamespace(fingerprint=lambda:'same')
    cfg={'baseline_validation_report':'validation.json','dataset_schema':'datasets_test','ks':[10,20]}
    with pytest.raises(ValueError,match='Replayed reference metrics'):
        runner.reference_results(None,cfg,{},inputs,{1:{1}},tmp_path)


def test_complete_tiny_read_only_run_reserves_holdout_and_never_loads_test_truth(database,tmp_path,monkeypatch):
    build(database)
    conn,_=database
    cfg=config(); cfg.update(dataset_schema='datasets_test',dimensions=[4],epochs=2,
        validation_epochs=[1,2],batch_size=4,evaluation_batch_size=1,encoding_batch_size=2,torch_threads=1)
    parts={p['split']:p for p in datasets.validate_protocol(protocol())}
    output=tmp_path/'reports'; output.mkdir()
    artifacts=tmp_path/'artifacts'; artifacts.mkdir()
    monkeypatch.setattr(runner,'ROOT',tmp_path)
    monkeypatch.setattr(runner,'code_hashes',lambda:{'test':'frozen'})
    monkeypatch.setattr(runner,'reference_results',lambda *args:{'replayed_on_same_truth':True,'results':[]})
    load_truth=baseline.load_truth
    accesses=[]
    def guarded_truth(conn,schema,split,inputs):
        assert split=='validation'
        assert (output/'plan.json').exists()
        plan=json.loads((output/'plan.json').read_text())
        assert plan['configuration']['reserved_confirmatory_holdout']['status']=='reserved_not_built_or_scored'
        accesses.append(split)
        return load_truth(conn,schema,split,inputs)
    monkeypatch.setattr(baseline,'load_truth',guarded_truth)
    before=conn.execute('SELECT COUNT(*),SUM(rating),SUM(rating_timestamp) FROM public.ratings').fetchone()
    with conn.transaction():
        conn.execute('SET TRANSACTION READ ONLY')
        report,selection=runner.run_experiment(conn,cfg,output,artifacts,parts)
    assert accesses==['validation']
    assert report['status']=='completed' and len(report['results'])==2
    assert not report['test_evaluated'] and not report['reserved_2022_holdout_built_or_scored']
    assert selection['confirmatory_test_result'] is None
    assert selection['validation_report_sha256']==baseline.digest(output/'validation.json')
    assert json.loads((output/'plan.json').read_text())['planned_checkpoint_evaluations']==2
    assert len({row['input_sha256'] for row in report['results']})==1
    assert len({row['truth_sha256'] for row in report['results']})==1
    assert before==conn.execute('SELECT COUNT(*),SUM(rating),SUM(rating_timestamp) FROM public.ratings').fetchone()
    selected=FittedTwoTower.load(artifacts/f"{selection['selected_model_id']}.npz")
    assert selected.epoch in [1,2]
    assert sorted(selected.genres)==['Action']
    rows=summarize(output)
    assert len(rows)==4
    assert all(row['split']=='development_validation_2020' for row in rows)
    with pytest.raises(FileExistsError):
        summarize(output)
    inputs=baseline.load_inputs(conn,'datasets_test',parts['validation'])
    user_rows=runner.load_features(conn,parts['validation']['feature_schema'],inputs.users,'user')
    item_rows=runner.load_features(conn,parts['validation']['feature_schema'],inputs.movie_ids,'item')
    user_vectors,_=selected.encode(user_rows,'user',batch_size=1)
    item_vectors,_=selected.encode(item_rows,'item',batch_size=2)
    truth=load_truth(conn,'datasets_test','validation',inputs)
    metrics,per_user=runner.evaluate(selected,inputs,truth,user_rows,item_rows,cfg)
    recorded=next(row for row in report['results'] if row['model_id']==selection['selected_model_id'])
    assert metrics['metrics']==recorded['metrics']
    for row,user in enumerate(inputs.users):
        scores=user_vectors[row]@item_vectors.T/float(np.sqrt(selected.dimensions))+float(selected.model.intercept)
        candidates=set(inputs.movie_ids)-set(inputs.seen[row])
        expected=sorted(candidates,key=lambda item:(-float(scores[np.searchsorted(inputs.movie_ids,item)]),int(item)))[:20]
        assert runner.top_k(scores,inputs.movie_ids,inputs.seen[row],20)==expected

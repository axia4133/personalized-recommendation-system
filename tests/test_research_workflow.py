"""Freeze barriers and the complete synthetic validation/confirmation workflow."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from src.data import build_temporal_datasets as datasets
from src.evaluation import run_baselines as base
from src.evaluation import run_two_tower as tower
from src.evaluation import run_research as runner
from src.evaluation.summarize_research import summarize
from src.models.baselines import ItemCosine,FittedMF
from src.models.research_tower import ResearchTower
from src.models.two_tower import train_epochs
from test_temporal_datasets import database,build,protocol


def config():
    return json.loads((runner.ROOT/'configs/research.json').read_text())


def test_grid_has23_cells_and_selection_never_chooses_a_lucky_replicate():
    cfg=config();runner.validate_config(cfg)
    grid=runner.cells(cfg)
    assert len(grid)==23 and sum(row['kind']=='ablation' for row in grid)==15
    assert len({(row['recipe_id'],row['seed']) for row in grid})==23
    rows=[{'seed':42,'model_id':'b','metrics':{'20':{'ndcg':.2,'recall':.4}}},
          {'seed':43,'model_id':'lucky','metrics':{'20':{'ndcg':.9,'recall':1}}},
          {'seed':42,'model_id':'a','metrics':{'20':{'ndcg':.2,'recall':.4}}}]
    assert runner.choose(rows,42)['model_id']=='a'


@pytest.mark.parametrize('field,value',[
    ('selection_seed',43),('seeds',[42]),('ks',[5,20]),('ablations',['full']),
    ('base_overrides',{'dimensions':64,'epochs':1}),('cutoff_utc','2021-01-01T00:00:00+00:00'),
    ('minimum_history_ratings',4),('positive_rating_threshold',3.5),('bootstrap_replicates',10),
    ('primary_comparator','popularity'),('user_history_bins',[5,100]),('recent_user_days',30),
])
def test_primary_protocol_edits_are_rejected(field,value):
    cfg=config();cfg[field]=value
    with pytest.raises(ValueError):runner.validate_config(cfg)


def test_invalid_sweeps_are_rejected():
    for field,value in [('learning_rate',0),('id_dropout',1),('batch_size',True),('unexpected',3)]:
        cfg=config();cfg['sweeps'][0].update(field=field,value=value)
        with pytest.raises(ValueError):runner.validate_config(cfg)
    cfg=config();cfg['sweeps'][0]['recipe_id']='full'
    with pytest.raises(ValueError):runner.validate_config(cfg)


def test_one_global_access_marker_blocks_new_validation_run_names(tmp_path,monkeypatch):
    monkeypatch.setattr(runner,'ROOT',tmp_path)
    runner.access_marker().parent.mkdir()
    runner.access_marker().write_text('{}')
    with pytest.raises(ValueError,match='accessed'):
        runner.run_validation(None,{},tmp_path/'another',tmp_path/'weights',{})


def test_all_phases_on_tiny_data_freeze_before_any_holdout_build_and_never_refit(database,tmp_path,monkeypatch):
    build(database)
    conn,_=database
    parts={row['split']:row for row in datasets.validate_protocol(protocol())}
    # Add future cases before freezing; no existing historical feature changes.
    conn.execute("INSERT INTO movies VALUES (14,'Future item','Action')")
    cutoff=1640995200
    rows=[(2,8,5,cutoff+1),(900,2,5,cutoff+2),(901,1,3,cutoff-1),
          (901,2,5,cutoff+3),(1,14,5,cutoff+4),(1,9,2,cutoff+5),
          (50,13,4,cutoff+6),(1,8,5,1672531200)]
    with conn.cursor() as cursor:
        cursor.executemany('INSERT INTO ratings VALUES (%s,%s,%s,%s)',rows)
    cfg=config();cfg.update(dataset_schema='datasets_test',holdout_schema='datasets_confirm_test',
                            holdout_feature_schema='features_confirm_test',tower_configuration='tower.json',
                            tower_validation_report='archived_validation.json')
    original_root=runner.ROOT
    tcfg=json.loads((original_root/'configs/two_tower.json').read_text())
    tcfg.update(hidden_dimensions=8,torch_threads=1,batch_size=4,evaluation_batch_size=2,encoding_batch_size=4)
    (tmp_path/'tower.json').write_text(json.dumps(tcfg))
    (tmp_path/'configs').mkdir()
    feature_cfg=json.loads((original_root/'configs/features.json').read_text())
    feature_cfg.update(inspect_query_plans=False)
    (tmp_path/'configs/features.json').write_text(json.dumps(feature_cfg))
    output=tmp_path/'reports';output.mkdir()
    artifacts=tmp_path/'artifacts';artifacts.mkdir()
    monkeypatch.setattr(runner,'ROOT',tmp_path)
    monkeypatch.setattr(runner,'code_hashes',lambda:{'test_code':'frozen'})
    pairs=conn.execute('SELECT user_id,movie_id,target_label FROM datasets_test.training_examples ORDER BY user_id,movie_id').fetchall()
    pairs=np.asarray(pairs)
    users=tower.load_features(conn,parts['train']['feature_schema'],np.unique(pairs[:,0]),'user')
    items=tower.load_features(conn,parts['train']['feature_schema'],np.unique(pairs[:,1]),'item')
    inputs=base.load_inputs(conn,'datasets_test',parts['validation'])
    vu=tower.load_features(conn,parts['validation']['feature_schema'],inputs.users,'user')
    vi=tower.load_features(conn,parts['validation']['feature_schema'],inputs.movie_ids,'item')
    truth=base.load_truth(conn,'datasets_test','validation',inputs)
    cell=runner.cells(cfg)[0];full_cfg,dim=runner.configuration_for(cell,cfg)
    full=ResearchTower.initialize(pairs,users,items,full_cfg,dim)
    train_epochs(full,pairs,users,items,lambda *args:None)
    metrics,_,_=runner.score_model(inputs,truth,full_cfg,{'family':'two_tower','model_id':'tower_d32_e1'},full,vu,vi)
    metrics['model_id']='tower_d32_e1'
    archived={'source_identity':base.source_identity(conn,'datasets_test',parts),
              'feature_sha256':{'training_users':tower.features_hash(users),'training_items':tower.features_hash(items)},
              'results':[metrics]}
    (tmp_path/'archived_validation.json').write_text(json.dumps(archived))
    pos=np.array(conn.execute('SELECT user_id,movie_id FROM datasets_test.training_observations WHERE rating>=4 ORDER BY user_id,movie_id').fetchall())
    fit_ids=np.array(conn.execute('SELECT DISTINCT movie_id FROM datasets_test.training_observations ORDER BY movie_id').fetchall()).ravel()
    cosine=ItemCosine.fit(pos,fit_ids,2,1);cosine.save(artifacts/'cosine.npz')
    mfconfig=dict(seed=42,torch_threads=1,mf_learning_rate=.01,mf_weight_decay=0,mf_epochs=1,mf_batch_size=4)
    mf,_=FittedMF.fit(pairs,2,mfconfig);mf.save(artifacts/'mf_d16.npz')
    comparator_specs={
        'item_cosine':{'family':'item_cosine','model_id':'cosine_n40_w0.9','neighbors':1,'weight':.9},
        'matrix_factorization':{'family':'matrix_factorization','model_id':'mf_d16','weight':.8},
        'popularity':{'family':'popularity','model_id':'popularity_positive_count'}}
    for specification in comparator_specs.values():
        current,_,_=runner.score_model(inputs,truth,full_cfg,specification,full,vu,vi,cosine,mf)
        legacy,_=base.evaluate(inputs,truth,full_cfg,specification,cosine=cosine,mf=mf)
        assert current['metrics']==legacy['metrics']
    comparator_paths=[str(path.relative_to(tmp_path)) for path in [artifacts/'cosine.npz',artifacts/'mf_d16.npz']]
    selection={'selected':comparator_specs,'artifact_sha256':{name:base.digest(tmp_path/name) for name in comparator_paths}}
    monkeypatch.setattr(runner,'archive_checks',lambda *args:(archived,{'configuration':mfconfig},selection))
    original_truth=base.load_truth;truth_access=[]
    def guarded_truth(conn,schema,split,inp):
        truth_access.append(split)
        if split=='confirmatory_2022':
            assert runner.access_marker().exists()
            assert (output/'selection.json').exists()
            assert json.loads((output/'selection.json').read_text())['status']=='frozen_before_2022_access'
        return original_truth(conn,schema,split,inp)
    monkeypatch.setattr(base,'load_truth',guarded_truth)
    before=runner.source_counts(conn)
    with conn.transaction():
        conn.execute('SET TRANSACTION READ ONLY')
        report,frozen=runner.run_validation(conn,cfg,output,artifacts,parts)
    assert len(report['results'])==23
    assert truth_access==['validation']
    assert frozen['selected']['seed']==42
    assert not runner.access_marker().exists()
    assert not conn.execute("SELECT 1 FROM pg_namespace WHERE nspname='features_confirm_test'").fetchone()
    # Tampering must fail before feature-building, target access, or marker creation.
    changed=copy.deepcopy(frozen);changed['selected']['seed']=43
    (output/'selection.json').write_text(json.dumps(changed))
    with pytest.raises(ValueError,match='validation winner'):
        runner.confirm(conn,cfg,output,artifacts,parts)
    assert not runner.access_marker().exists()
    (output/'selection.json').write_text(json.dumps(frozen))
    # Confirmation may encode/load fixed models, but may never fit any of them.
    monkeypatch.setattr(runner,'train_epochs',lambda *args:pytest.fail('Holdout refit'))
    monkeypatch.setattr(ResearchTower,'initialize',lambda *args:pytest.fail('Holdout initialization/fitting'))
    holdout=runner.confirm(conn,cfg,output,artifacts,parts)
    assert holdout['status']=='completed'
    assert truth_access==['validation','confirmatory_2022']
    assert len(holdout['results'])==4
    assert len({row['truth_sha256'] for row in holdout['results']})==1
    assert len({row['input_sha256'] for row in holdout['results']})==1
    assert holdout['learned_artifacts_unchanged']
    assert holdout['frozen_at_utc']<holdout['truth_loaded_at_utc']
    assert runner.source_counts(conn)==before
    assert len(summarize(output))==54
    with pytest.raises(FileExistsError):summarize(output)
    # The same global reservation blocks confirmation under any fresh run name.
    another=tmp_path/'another';another.mkdir()
    for name in ['selection.json','validation.json','plan.json']:
        (another/name).write_bytes((output/name).read_bytes())
    with pytest.raises(ValueError,match='access record'):
        runner.confirm(conn,cfg,another,artifacts,parts)

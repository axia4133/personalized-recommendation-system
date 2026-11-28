"""Candidate/temporal integration and validation-to-test selection barriers."""

import copy
import json

import numpy as np
import pytest

from src.data import build_temporal_datasets as datasets
from src.evaluation import run_baselines as runner
from src.evaluation.summarize_baselines import summarize
from src.models.baselines import FittedMF, ItemCosine, top_k
from test_temporal_datasets import database, build, protocol  # Shared disposable DB fixture.


def config():
    return json.loads((runner.ROOT/'configs/baselines.json').read_text())


def test_selection_uses_ndcg_then_recall_then_lexical_id():
    def row(name, ndcg, recall):
        return {'specification':{'family':'test','model_id':name},
                'metrics':{'20':{'ndcg':ndcg,'recall':recall}}}
    assert runner.choose_models([row('z',.3,.9),row('b',.4,.5),row('a',.4,.5),row('c',.4,.2)])['test']['model_id']=='a'


@pytest.mark.parametrize('key,value',[
    ('ks',[5,20]),('selection_metric','recall@20'),('reference_items',0),
    ('mf_epochs',0),('mf_learning_rate',float('nan')),('mf_weight_decay',-1),
    ('mf_weight',1.1),('cosine_neighbors',[257]),('cosine_weights',[]),
    ('mf_dimensions',[16,16]),('evaluation_batch_size',True),
])
def test_invalid_config_is_rejected(key,value):
    cfg=config(); cfg[key]=value
    with pytest.raises(ValueError):
        runner.validate_config(cfg)


def test_selection_rejects_changed_code_configuration_or_weights(tmp_path,monkeypatch):
    cfg=config()
    checkpoint=tmp_path/'weights.npz'; checkpoint.write_bytes(b'frozen')
    monkeypatch.setattr(runner,'ROOT',tmp_path)
    monkeypatch.setattr(runner,'code_hashes',lambda:{'code':'one'})
    selection={'configuration':cfg,'code_sha256':{'code':'one'},'status':'frozen_before_test',
        'selected':dict.fromkeys(['popularity','item_cosine','matrix_factorization']),
        'artifact_sha256':{'weights.npz':runner.digest(checkpoint)}}
    runner.check_selection(selection,cfg)
    changed=copy.deepcopy(cfg); changed['seed']+=1
    with pytest.raises(ValueError,match='Code/configuration'):
        runner.check_selection(selection,changed)
    monkeypatch.setattr(runner,'code_hashes',lambda:{'code':'two'})
    with pytest.raises(ValueError,match='Code/configuration'):
        runner.check_selection(selection,cfg)
    monkeypatch.setattr(runner,'code_hashes',lambda:{'code':'one'})
    checkpoint.write_bytes(b'changed')
    with pytest.raises(ValueError,match='artifact changed'):
        runner.check_selection(selection,cfg)


def test_sql_exports_use_exact_history_and_exhaustive_candidates(database):
    build(database)
    conn,_=database
    parts={p['split']:p for p in datasets.validate_protocol(protocol())}
    inputs=runner.load_inputs(conn,'datasets_test',parts['validation'])
    truth=runner.load_truth(conn,'datasets_test','validation',inputs)
    with conn.transaction():
        positives=runner.stream_array(conn,runner.query('003_training_positives.sql','datasets_test'),{'threshold':4})
    assert (1,5) not in set(map(tuple,positives))  # Exactly validation cutoff, not fitting.
    assert (1,3) in set(map(tuple,positives))  # 2019 positive is allowed in pre2020 fitting.
    for row,user in enumerate(inputs.users):
        actual=top_k(inputs.popularity,inputs.movie_ids,inputs.seen[row],100)
        expected=datasets.evaluation_candidates(conn,'datasets_test','validation',int(user))
        assert set(actual)==set(expected)
        assert truth[int(user)]<=set(actual)
    original=inputs.fingerprint()
    # Future target changes cannot change a candidate mask, SQL score, or input profile.
    conn.execute("UPDATE datasets_test.label_events SET rating=0.5 WHERE split='validation'")
    conn.execute("DELETE FROM datasets_test.positive_truth WHERE split='validation'")
    assert runner.load_inputs(conn,'datasets_test',parts['validation']).fingerprint()==original


def test_complete_tiny_workflow_freezes_before_test_and_preserves_sources(database,tmp_path,monkeypatch):
    build(database)
    conn,_=database
    cfg=config()
    cfg.update(dataset_schema='datasets_test',reference_items=2,cosine_neighbors=[1],cosine_weights=[.5],
               mf_dimensions=[2],mf_epochs=2,mf_batch_size=4,evaluation_batch_size=1,torch_threads=1)
    parts={p['split']:p for p in datasets.validate_protocol(protocol())}
    output=tmp_path/'reports'; output.mkdir()
    artifacts=tmp_path/'artifacts'; artifacts.mkdir()
    monkeypatch.setattr(runner,'ROOT',tmp_path)
    monkeypatch.setattr(runner,'code_hashes',lambda:{'test_code':'frozen'})
    original_truth=runner.load_truth
    accesses=[]
    def guarded_truth(conn,schema,split,inputs):
        if split=='test':
            assert (output/'selection.json').exists()
            assert (output/'test_started.json').exists()
            assert json.loads((output/'selection.json').read_text())['status']=='frozen_before_test'
        accesses.append(split)
        return original_truth(conn,schema,split,inputs)
    monkeypatch.setattr(runner,'load_truth',guarded_truth)
    source_before=conn.execute('SELECT COUNT(*),SUM(rating),SUM(rating_timestamp) FROM public.ratings').fetchone()
    with conn.transaction():
        conn.execute('SET TRANSACTION READ ONLY')
        runner.run_validation(conn,cfg,output,artifacts,parts)
    assert accesses==['validation']
    selection=json.loads((output/'selection.json').read_text())
    hashes=selection['artifact_sha256'].copy()
    tampered=copy.deepcopy(selection)
    tampered['selected']['item_cosine']['weight']=.6
    (output/'selection.json').write_text(json.dumps(tampered))
    with pytest.raises(ValueError,match='validation winners'):
        runner.run_test(conn,cfg,output,parts)
    assert not (output/'test_started.json').exists()
    tampered=copy.deepcopy(selection)
    tampered['source_identity']['database']='some_other_database'
    (output/'selection.json').write_text(json.dumps(tampered))
    with pytest.raises(ValueError,match='lineage changed'):
        runner.run_test(conn,cfg,output,parts)
    assert accesses==['validation']
    (output/'selection.json').write_text(json.dumps(selection))
    with conn.transaction():
        conn.execute('SET TRANSACTION READ ONLY')
        runner.run_test(conn,cfg,output,parts)
    assert accesses==['validation','test']
    report=json.loads((output/'test.json').read_text())
    assert report['learned_artifacts_unchanged']
    assert report['selection_frozen_at_utc']<=report['test_truth_loaded_at_utc']
    assert len({r['input_sha256'] for r in report['results']})==1
    assert len(report['results'])==3
    assert hashes=={name:runner.digest(tmp_path/name) for name in hashes}
    assert conn.execute('SELECT COUNT(*),SUM(rating),SUM(rating_timestamp) FROM public.ratings').fetchone()==source_before
    rows=summarize(output)
    assert len(rows)==12
    assert {row['phase'] for row in rows}=={'validation','test'}
    assert all(row['selected']=='true' for row in rows)
    assert (output/'comparison.csv').read_text().startswith('phase,family,model_id,selected,k,')
    with pytest.raises(FileExistsError):
        summarize(output)
    with pytest.raises(FileExistsError):
        runner.run_test(conn,cfg,output,parts)


def test_paired_bootstrap_has_known_constant_difference_and_reproducible_intervals():
    selected={'popularity':{'model_id':'pop'},'matrix_factorization':{'model_id':'mf'}}
    base={str(u):{'20':{'recall':.2,'ndcg':.1}} for u in range(1,6)}
    model={str(u):{'20':{'recall':.5,'ndcg':.2}} for u in range(1,6)}
    result=runner.paired_intervals({'pop':base,'mf':model},selected,42,100)
    assert result==runner.paired_intervals({'pop':base,'mf':model},selected,42,100)
    differences=result['differences']['matrix_factorization']
    assert differences['recall']['mean_difference']==pytest.approx(.3)
    assert differences['recall']['percentile_95_interval']==pytest.approx([.3,.3])


def test_paired_bootstrap_aligns_heterogeneous_users_despite_mapping_order():
    selected={'popularity':{'model_id':'pop'},'matrix_factorization':{'model_id':'mf'}}
    base={str(u):{'20':{'recall':value,'ndcg':value}} for u,value in [(1,0),(2,.5),(3,1)]}
    model={str(u):{'20':{'recall':value,'ndcg':value}} for u,value in [(3,.9),(1,.1),(2,.4)]}
    result=runner.paired_intervals({'pop':base,'mf':model},selected,42,1000)
    values=result['differences']['matrix_factorization']['recall']
    assert values['mean_difference']==pytest.approx(-.1/3)
    assert values['percentile_95_interval']==pytest.approx([-.1,.1])
    reordered=dict(reversed(list(model.items())))
    assert result==runner.paired_intervals({'pop':base,'mf':reordered},selected,42,1000)

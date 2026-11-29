"""Timing summaries and actual HTTP round-trips on a disposable tiny bundle."""

import os
import numpy as np
import pytest

from src.serving.benchmark import latency_summary,exact_ids,native_server,measure
from src.serving.bundle import Bundle
from src.serving.retrieval import Recommender
from test_serving_api import create_bundle


def test_latency_summary_uses_ms_and_declared_percentiles():
    result=latency_summary([1,2,3,4,5])
    assert result['requests']==5 and result['mean_ms']==3 and result['p50_ms']==3
    assert result['p95_ms']==pytest.approx(4.8)


@pytest.mark.parametrize('values',[[],[-1],[float('nan')],[float('inf')]])
def test_invalid_latency_samples_are_rejected(values):
    with pytest.raises(ValueError):latency_summary(values)


def test_partition_and_full_sort_oracle_agree(tmp_path):
    create_bundle(tmp_path)
    bundle=Bundle.load(tmp_path)
    try:
        service=Recommender(bundle)
        for user in bundle.supported_users:
            assert exact_ids(service,int(user),20)==exact_ids(service,int(user),20,True)
    finally:bundle.close()


@pytest.mark.skipif(os.getenv('RECSYS_TEST_HTTP')!='1',reason='Set RECSYS_TEST_HTTP=1 for a real localhost subprocess')
def test_real_native_server_and_http_latency_workflow(tmp_path):
    create_bundle(tmp_path)
    bundle=Bundle.load(tmp_path)
    try:
        with native_server(tmp_path) as (url,health,startup,pid):
            report=measure(bundle,url,'synthetic',samples=2,repeats=1)
            assert startup>0 and pid>0
            assert report['full_sort_and_http_rank_agreement']
            assert report['http_end_to_end']['requests']==2
            assert report['http_error_contract']=={'invalid_user':422,'unknown_user':404,'invalid_k':422}
            assert not report['heldout_labels_read'] and not report['model_changed']
    finally:bundle.close()

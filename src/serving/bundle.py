"""Validated read-only NumPy bundle; API runtime needs no Torch or database."""

from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
from pathlib import Path

import numpy as np

ARRAYS={'user_ids':'int64','movie_ids':'int64','user_vectors':'float32','item_vectors':'float32',
        'history_counts':'int64','seen_indptr':'int64','seen_indices':'int32'}
FILES={name+'.npy' for name in ARRAYS}|{'movies.json'}


class BundleError(ValueError):
    pass


def file_sha256(path):
    hasher=hashlib.sha256()
    with Path(path).open('rb') as stream:
        while chunk:=stream.read(1024*1024):
            hasher.update(chunk)
    return hasher.hexdigest()


@dataclass
class Bundle:
    manifest: dict
    user_ids: np.ndarray
    movie_ids: np.ndarray
    user_vectors: np.ndarray
    item_vectors: np.ndarray
    history_counts: np.ndarray
    seen_indptr: np.ndarray
    seen_indices: np.ndarray
    titles: list[str]

    @classmethod
    def load(cls,path):
        path=Path(path)
        values={}
        try:
            manifest=json.loads((path/'manifest.json').read_text())
            if manifest['format_version']!=1 or manifest['status']!='complete':
                raise BundleError('Unsupported or incomplete serving bundle')
            if set(manifest['files'])!=FILES:
                raise BundleError('Bundle component list differs from the fixed format')
            for name,expected in manifest['files'].items():
                if file_sha256(path/name)!=expected:
                    raise BundleError(f'Bundle checksum mismatch: {name}')
            for name,dtype in ARRAYS.items():
                array=np.load(path/(name+'.npy'),mmap_mode='r',allow_pickle=False)
                values[name]=array
                if array.dtype!=np.dtype(dtype):
                    raise BundleError(f'Incorrect bundle dtype: {name}')
            movies=json.loads((path/'movies.json').read_text())
            bundle=cls(manifest,**values,titles=[row['title'] for row in movies])
            bundle.validate(movies)
            return bundle
        except Exception as exc:
            for value in values.values():
                mapping=getattr(value,'_mmap',None)
                if mapping is not None:mapping.close()
            if isinstance(exc,BundleError):raise
            raise BundleError(f'Cannot load serving bundle: {type(exc).__name__}') from exc

    def validate(self,movies):
        m=self.manifest
        for name in ['dimensions','minimum_history','maximum_k','users','catalog_movies']:
            if type(m[name]) is not int or m[name]<1:
                raise BundleError(f'Invalid bundle metadata: {name}')
        for name in ['supported_users','history_rows','cutoff_epoch']:
            if type(m[name]) is not int or m[name]<0:
                raise BundleError(f'Invalid bundle count: {name}')
        if type(m['intercept']) not in (int,float):
            raise BundleError('Score intercept must be a finite number')
        date=datetime.fromisoformat(m['as_of_utc'])
        if date.tzinfo is None or date.utcoffset().total_seconds()!=0 or date.timestamp()!=m['cutoff_epoch']:
            raise BundleError('Bundle cutoff must explicitly match UTC snapshot time')
        if not isinstance(m['model_id'],str) or not m['model_id'] or not np.isfinite(m['intercept']):
            raise BundleError('Invalid model identity or score intercept')
        if m['score_rule']!='dot/sqrt(dimensions)+intercept':
            raise BundleError('Unknown ranking score rule')
        for name in ['user_ids','movie_ids']:
            ids=getattr(self,name)
            if ids.ndim!=1 or len(ids)==0 or np.any(ids<=0) or np.any(np.diff(ids)<=0):
                raise BundleError('Bundle entity IDs must be positive, unique, sorted vectors')
        users=len(self.user_ids); items=len(self.movie_ids)
        if m['users']!=users or m['catalog_movies']!=items:
            raise BundleError('Entity counts disagree with manifest')
        if self.user_vectors.shape!=(users,m['dimensions']) or self.item_vectors.shape!=(items,m['dimensions']):
            raise BundleError('Representation shapes disagree with entity IDs')
        for matrix in [self.user_vectors,self.item_vectors]:
            for start in range(0,len(matrix),4096):
                if not np.isfinite(matrix[start:start+4096]).all():
                    raise BundleError('Representations must be finite')
        if self.history_counts.shape!=(users,) or np.any(self.history_counts<0) or np.any(self.history_counts>items):
            raise BundleError('Invalid history counts')
        if self.seen_indptr.shape!=(users+1,) or self.seen_indices.ndim!=1:
            raise BundleError('Invalid seen CSR shapes')
        if self.seen_indptr[0]!=0 or self.seen_indptr[-1]!=len(self.seen_indices) or not np.array_equal(np.diff(self.seen_indptr),self.history_counts):
            raise BundleError('Seen CSR pointers/counts disagree')
        boundaries=self.seen_indptr[1:-1]
        for start in range(0,len(self.seen_indices),1000000):
            end=min(start+1000000,len(self.seen_indices))
            chunk=self.seen_indices[max(0,start-1):end]
            if np.any(chunk<0) or np.any(chunk>=items):
                raise BundleError('Seen item position is outside the catalog')
            bad=np.flatnonzero(np.diff(chunk)<=0)+max(0,start-1)+1
            if len(bad):
                at=np.searchsorted(boundaries,bad)
                valid=at<len(boundaries)
                valid[valid]&=boundaries[at[valid]]==bad[valid]
                if not valid.all():
                    raise BundleError('Seen positions must be strictly ordered within each user')
        if len(movies)!=items or any(row['movie_id']!=int(mid) or not isinstance(row['title'],str)
                                    for row,mid in zip(movies,self.movie_ids)):
            raise BundleError('Movie display metadata is not aligned with the catalog')
        supported=int(np.count_nonzero(self.history_counts>=m['minimum_history']))
        if m['supported_users']!=supported or m['history_rows']!=len(self.seen_indices):
            raise BundleError('Supported-user/history totals disagree with manifest')

    @property
    def supported_users(self):
        return self.user_ids[self.history_counts>=self.manifest['minimum_history']]

    def seen(self,row):
        return self.seen_indices[self.seen_indptr[row]:self.seen_indptr[row+1]]

    def close(self):
        for name in ARRAYS:
            mapping=getattr(getattr(self,name),'_mmap',None)
            if mapping is not None:mapping.close()

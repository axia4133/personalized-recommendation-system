"""Exact inner-product top-K with a deterministic item-ID tie break."""

import numpy as np
from src.serving.bundle import BundleError


class UnknownUserError(LookupError):
    pass


class InsufficientHistoryError(ValueError):
    pass


def top_k_positions(scores,movie_ids,seen,k):
    if type(k) is not int or k<1:
        raise ValueError('K must be a positive integer')
    scores=np.asarray(scores);movie_ids=np.asarray(movie_ids);seen=np.asarray(seen)
    if scores.ndim!=1 or scores.shape!=movie_ids.shape or not np.isfinite(scores).all():
        raise BundleError('Invalid ranking score vector')
    if np.any(movie_ids<=0) or np.any(np.diff(movie_ids)<=0):
        raise BundleError('Ranking catalog must be strictly sorted unique movie IDs')
    if seen.ndim!=1 or (len(seen) and (not np.issubdtype(seen.dtype,np.integer) or np.any(seen<0) or np.any(seen>=len(scores)))):
        raise BundleError('Invalid seen item positions')
    available=np.ones(len(scores),dtype=bool);available[seen.astype(np.int64)]=False
    eligible=np.flatnonzero(available);take=min(k,len(eligible))
    if not take:return np.array([],dtype=np.int64)
    values=scores[eligible]
    threshold=np.partition(values,len(values)-take)[len(values)-take]
    better=eligible[values>threshold]
    tied=eligible[values==threshold][:take-len(better)]
    selected=np.concatenate((better,tied))
    return selected[np.lexsort((movie_ids[selected],-scores[selected]))]


class Recommender:
    def __init__(self,bundle):
        self.bundle=bundle

    def user_row(self,user_id):
        if type(user_id) is not int or not 1<=user_id<=2147483647:
            raise ValueError('User ID must be a positive PostgreSQL integer')
        row=int(np.searchsorted(self.bundle.user_ids,user_id))
        if row==len(self.bundle.user_ids) or self.bundle.user_ids[row]!=user_id:
            raise UnknownUserError('User is absent from this historical snapshot')
        if self.bundle.history_counts[row]<self.bundle.manifest['minimum_history']:
            raise InsufficientHistoryError('At least five historical ratings are required')
        return row

    def scores(self,row):
        # Explicit float64 accumulation avoids BLAS-backend-dependent float32
        # cutoff ties. Vectors/weights remain unchanged float32 exports.
        values=np.einsum('ij,j->i',self.bundle.item_vectors,self.bundle.user_vectors[row],
                         dtype=np.float64,optimize=False)/float(np.sqrt(self.bundle.manifest['dimensions']))
        values+=self.bundle.manifest['intercept']
        return values

    def recommend(self,user_id,k=10):
        if type(k) is not int or not 1<=k<=self.bundle.manifest['maximum_k']:
            raise ValueError('K is outside the supported range')
        row=self.user_row(user_id);scores=self.scores(row)
        positions=top_k_positions(scores,self.bundle.movie_ids,self.bundle.seen(row),k)
        return {'user_id':user_id,'as_of_utc':self.bundle.manifest['as_of_utc'],
            'model_version':self.bundle.manifest['model_id'],
            'recommendations':[{'movie_id':int(self.bundle.movie_ids[pos]),'title':self.bundle.titles[pos],
                                 'score':float(scores[pos])} for pos in positions]}

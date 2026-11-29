"""Independent PyTorch user/item towers with train-only preprocessing.

Unknown IDs map to a fixed zero embedding and still use their own historical
features. No pair-specific cross feature can enter the separately cached towers.
"""

from dataclasses import dataclass
import json

import numpy as np
import torch
from torch import nn

from src.models.baselines import lookup_ids

USER_FEATURES = ['log_rating_count','mean_rating','rating_stddev','log_recent_rating_count',
                 'log_days_since_last_rating','log_ratings_per_active_day','known_genre_history_fraction']
ITEM_FEATURES = ['log_rating_count','mean_rating','shrunk_mean_rating','log_recent_rating_count',
                 'log_days_since_last_rating','log_days_since_first_observed_rating',
                 'recent_rating_share','has_known_genres']


@dataclass
class FeatureRows:
    ids: np.ndarray
    numeric: np.ndarray
    genres: list

    def __post_init__(self):
        self.ids = np.asarray(self.ids,dtype=np.int64)
        self.numeric = np.asarray(self.numeric,dtype=np.float64)
        if (self.ids.ndim!=1 or len(self.ids)==0 or np.any(self.ids<=0)
                or np.any(np.diff(self.ids)<=0)):
            raise ValueError('Feature IDs must be nonempty, positive, unique, sorted')
        if self.numeric.ndim!=2 or len(self.numeric)!=len(self.ids) or len(self.genres)!=len(self.ids):
            raise ValueError('Feature row shapes disagree')
        if np.isinf(self.numeric).any():
            raise ValueError('Feature values cannot be infinite')


@dataclass
class NumericScaler:
    median: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    clip: float

    @classmethod
    def fit(cls, numeric, clip):
        values=np.asarray(numeric,dtype=np.float64)
        if values.ndim!=2 or len(values)==0 or np.isinf(values).any() or not np.isfinite(clip) or clip<=0:
            raise ValueError('Invalid numeric fitting matrix or clip')
        median=np.array([np.median(col[~np.isnan(col)]) if np.any(~np.isnan(col)) else 0.0
                         for col in values.T])
        imputed=np.where(np.isnan(values),median,values)
        mean=imputed.mean(axis=0)
        scale=imputed.std(axis=0)
        scale=np.where(scale<1e-8,1.0,scale)
        return cls(median,mean,scale,float(clip))

    def transform(self,numeric):
        values=np.asarray(numeric,dtype=np.float64)
        if values.ndim!=2 or values.shape[1]!=len(self.mean) or np.isinf(values).any():
            raise ValueError('Invalid numeric inference matrix')
        imputed=np.where(np.isnan(values),self.median,values)
        return np.clip((imputed-self.mean)/self.scale,-self.clip,self.clip).astype(np.float32)


def genre_matrix(rows,vocabulary,kind):
    if kind not in ('user','item'):
        raise ValueError('Feature kind must be user or item')
    matrix=np.zeros((len(rows),len(vocabulary)),dtype=np.float32)
    positions={genre:col for col,genre in enumerate(vocabulary)}
    for row,values in enumerate(rows):
        if kind=='user':
            for genre,value in values.items():
                if genre in positions:
                    matrix[row,positions[genre]]=float(value)
        else:
            for genre in values:
                if genre in positions:
                    matrix[row,positions[genre]]=1
    if not np.isfinite(matrix).all():
        raise ValueError('Genre features must be finite')
    return matrix


def embedding_indices(ids,vocabulary):
    positions,known=lookup_ids(ids,vocabulary)
    return np.where(known,positions+1,0).astype(np.int64),known


class Tower(nn.Module):
    def __init__(self,ids,features,config,dimensions):
        super().__init__()
        self.embedding=nn.Embedding(ids+1,config['id_embedding_dimensions'],padding_idx=0)
        nn.init.normal_(self.embedding.weight,std=.05)
        with torch.no_grad():
            self.embedding.weight[0].zero_()
        self.id_dropout=config['id_dropout']
        self.network=nn.Sequential(
            nn.Linear(config['id_embedding_dimensions']+features,config['hidden_dimensions']),
            nn.ReLU(),nn.Dropout(config['dropout']),
            nn.Linear(config['hidden_dimensions'],dimensions))

    def forward(self,ids,features):
        if self.training and self.id_dropout:
            ids=ids.masked_fill(torch.rand(ids.shape,device=ids.device)<self.id_dropout,0)
        return self.network(torch.cat((self.embedding(ids),features),dim=1))


class TwoTower(nn.Module):
    def __init__(self,users,items,user_features,item_features,config,dimensions,prior):
        super().__init__()
        if not 0<prior<1:
            raise ValueError('Training needs both positive and sampled unknown targets')
        self.user_tower=Tower(users,user_features,config,dimensions)
        self.item_tower=Tower(items,item_features,config,dimensions)
        self.dimensions=dimensions
        self.register_buffer('intercept',torch.tensor(float(np.log(prior/(1-prior))),dtype=torch.float32))

    def forward(self,user_ids,item_ids,user_features,item_features):
        users=self.user_tower(user_ids,user_features)
        items=self.item_tower(item_ids,item_features)
        return (users*items).sum(dim=1)/np.sqrt(self.dimensions)+self.intercept


@dataclass
class FittedTwoTower:
    model: TwoTower
    user_ids: np.ndarray
    item_ids: np.ndarray
    genres: list
    user_scaler: NumericScaler
    item_scaler: NumericScaler
    config: dict
    dimensions: int
    epoch: int=0

    @classmethod
    def initialize(cls,pairs,user_rows,item_rows,config,dimensions):
        pairs=np.asarray(pairs,dtype=np.int64)
        if pairs.ndim!=2 or pairs.shape[1]!=3 or len(pairs)==0 or not np.isin(pairs[:,2],[0,1]).all():
            raise ValueError('Training pairs must have user, item, and binary contrast target')
        users=np.unique(pairs[:,0]); items=np.unique(pairs[:,1])
        if not np.array_equal(user_rows.ids,users) or not np.array_equal(item_rows.ids,items):
            raise ValueError('Preprocessing rows must be exactly unique supervised training IDs')
        if user_rows.numeric.shape[1]!=len(USER_FEATURES) or item_rows.numeric.shape[1]!=len(ITEM_FEATURES):
            raise ValueError('Numeric fields differ from the frozen tower feature contract')
        torch.set_num_threads(config['torch_threads'])
        torch.manual_seed(config['seed'])
        torch.use_deterministic_algorithms(True)
        genres=sorted({genre for values in item_rows.genres for genre in values})
        u_scaler=NumericScaler.fit(user_rows.numeric,config['standardized_feature_clip'])
        i_scaler=NumericScaler.fit(item_rows.numeric,config['standardized_feature_clip'])
        model=TwoTower(len(users),len(items),len(USER_FEATURES)+len(genres),len(ITEM_FEATURES)+len(genres),
                       config,dimensions,float(pairs[:,2].mean()))
        return cls(model,users,items,genres,u_scaler,i_scaler,dict(config),dimensions)

    def features(self,rows,kind):
        scaler=self.user_scaler if kind=='user' else self.item_scaler
        return np.concatenate((scaler.transform(rows.numeric),genre_matrix(rows.genres,self.genres,kind)),axis=1)

    def encode(self,rows,kind,batch_size=None):
        if kind not in ('user','item'):
            raise ValueError('Feature kind must be user or item')
        vocab=self.user_ids if kind=='user' else self.item_ids
        indices,known=embedding_indices(rows.ids,vocab)
        features=self.features(rows,kind)
        batch_size=batch_size or self.config['encoding_batch_size']
        if type(batch_size) is not int or batch_size<1:
            raise ValueError('Encoding batch size must be positive')
        tower=self.model.user_tower if kind=='user' else self.model.item_tower
        self.model.eval()
        chunks=[]
        with torch.no_grad():
            for start in range(0,len(rows.ids),batch_size):
                vectors=tower(torch.from_numpy(indices[start:start+batch_size]),
                              torch.from_numpy(features[start:start+batch_size]))
                chunks.append(vectors.cpu().numpy())
        result=np.concatenate(chunks)
        if not np.isfinite(result).all():
            raise ValueError('Encoded representations must be finite')
        return result,known

    def save(self,path):
        values={'user_ids':self.user_ids,'item_ids':self.item_ids,'genres':np.array(self.genres,dtype=str),
                'configuration':np.array(json.dumps(self.config,sort_keys=True)),
                'dimensions':self.dimensions,'epoch':self.epoch}
        for kind,scaler in [('user',self.user_scaler),('item',self.item_scaler)]:
            for key in ('median','mean','scale','clip'):
                values[f'{kind}_scaler_{key}']=getattr(scaler,key)
        values.update({f'state__{key}':value.detach().cpu().numpy()
                       for key,value in self.model.state_dict().items()})
        np.savez_compressed(path,**values)

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as data:
            cfg=json.loads(str(data['configuration']))
            genres=data['genres'].tolist()
            users=data['user_ids']; items=data['item_ids']
            dimensions=int(data['dimensions'])
            model=TwoTower(len(users),len(items),len(USER_FEATURES)+len(genres),len(ITEM_FEATURES)+len(genres),
                           cfg,dimensions,.5)
            state={key.removeprefix('state__'):torch.from_numpy(data[key].copy())
                   for key in data.files if key.startswith('state__')}
            model.load_state_dict(state,strict=True)
            def scaler(kind):
                return NumericScaler(data[f'{kind}_scaler_median'],data[f'{kind}_scaler_mean'],
                                     data[f'{kind}_scaler_scale'],float(data[f'{kind}_scaler_clip']))
            result=cls(model,users,items,genres,scaler('user'),scaler('item'),cfg,dimensions,int(data['epoch']))
        model.eval()
        return result


def train_epochs(fitted,pairs,user_rows,item_rows,on_checkpoint):
    """Fit only supervised training pairs; the callback may score validation.

    Callback results never change optimization or early-stop training: all fixed
    epochs run. Preserve CPU RNG across callback work (encoding/loading models).
    """
    config=fitted.config
    users,known_users=embedding_indices(pairs[:,0],fitted.user_ids)
    items,known_items=embedding_indices(pairs[:,1],fitted.item_ids)
    if not known_users.all() or not known_items.all():
        raise ValueError('Fitting pairs contain unknown IDs')
    user_features=torch.from_numpy(fitted.features(user_rows,'user'))
    item_features=torch.from_numpy(fitted.features(item_rows,'item'))
    user_index=torch.from_numpy(users); item_index=torch.from_numpy(items)
    targets=torch.tensor(pairs[:,2],dtype=torch.float32)
    optimizer=torch.optim.Adam(fitted.model.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
    generator=torch.Generator().manual_seed(config['seed'])
    losses=[]
    for epoch in range(1,config['epochs']+1):
        order=torch.randperm(len(pairs),generator=generator)
        fitted.model.train()
        total=0.0; max_gradient=0.0
        for start in range(0,len(order),config['batch_size']):
            batch=order[start:start+config['batch_size']]
            u=user_index[batch]; i=item_index[batch]
            optimizer.zero_grad(set_to_none=True)
            logits=fitted.model(u,i,user_features[u-1],item_features[i-1])
            loss=nn.functional.binary_cross_entropy_with_logits(logits,targets[batch])
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite two-tower contrast loss')
            loss.backward()
            norm=nn.utils.clip_grad_norm_(fitted.model.parameters(),config['gradient_clip_norm'],error_if_nonfinite=True)
            max_gradient=max(max_gradient,float(norm))
            optimizer.step()
            total+=float(loss.detach())*len(batch)
        fitted.epoch=epoch
        losses.append({'epoch':epoch,'contrast_bce':total/len(pairs),'maximum_preclip_gradient_norm':max_gradient})
        print(f'Two-tower d={fitted.dimensions}, epoch={epoch}, contrast BCE={losses[-1]["contrast_bce"]:.6f}',flush=True)
        if epoch in config['validation_epochs']:
            with torch.random.fork_rng(devices=[]):
                on_checkpoint(fitted,losses.copy())
    return losses

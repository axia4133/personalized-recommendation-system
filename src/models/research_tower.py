"""Matched-capacity retrained ablations without changing archived tower code."""

import torch
from src.models.two_tower import FittedTwoTower, USER_FEATURES, ITEM_FEATURES

ABLATIONS={'full','no_genres','no_user_history','no_item_statistics','no_ids'}


class ResearchTower(FittedTwoTower):
    @classmethod
    def initialize(cls,pairs,user_rows,item_rows,config,dimensions):
        ablation=config.get('ablation','full')
        if ablation not in ABLATIONS:
            raise ValueError('Unknown feature ablation')
        fitted=super().initialize(pairs,user_rows,item_rows,config,dimensions)
        if ablation=='no_ids':
            for tower in [fitted.model.user_tower,fitted.model.item_tower]:
                with torch.no_grad():
                    tower.embedding.weight.zero_()
                tower.embedding.weight.requires_grad_(False)
        return fitted

    def features(self,rows,kind):
        values=super().features(rows,kind)
        ablation=self.config.get('ablation','full')
        if ablation not in ABLATIONS:
            raise ValueError('Unknown feature ablation')
        numeric=len(USER_FEATURES if kind=='user' else ITEM_FEATURES)
        # Mask AFTER frozen train-only scaling, identically at fit/inference.
        # Keep widths/vocabulary fixed so removing metadata cannot sneak back in
        # through a missingness/known-genre numeric indicator.
        if ablation=='no_genres':
            values[:,numeric:]=0
            values[:,6 if kind=='user' else 7]=0
        elif ablation=='no_user_history' and kind=='user':
            values[:]=0
        elif ablation=='no_item_statistics' and kind=='item':
            values[:,:7]=0
        return values

    @classmethod
    def load(cls,path):
        fitted=super().load(path)
        if fitted.config.get('ablation')=='no_ids':
            for tower in [fitted.model.user_tower,fitted.model.item_tower]:
                if torch.count_nonzero(tower.embedding.weight).item():
                    raise ValueError('No-ID checkpoint contains nonzero ID embeddings')
                tower.embedding.weight.requires_grad_(False)
        return fitted

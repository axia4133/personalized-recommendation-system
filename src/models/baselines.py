"""Transparent local baselines; fitted state is independent of held-out labels."""

from dataclasses import dataclass
import numpy as np
from scipy import sparse
from scipy.special import expit
import torch
from torch import nn


def lookup_ids(ids, fitted_ids):
    """Vectorized lookup; unknown indices are clipped and must be masked."""
    ids = np.asarray(ids, dtype=np.int64)
    fitted_ids = np.asarray(fitted_ids, dtype=np.int64)
    if len(fitted_ids) == 0:
        raise ValueError("Fitted vocabulary is empty")
    indices = np.minimum(np.searchsorted(fitted_ids, ids), len(fitted_ids) - 1)
    return indices, fitted_ids[indices] == ids


def popularity_scores(counts):
    counts = np.asarray(counts, dtype=np.float64)
    if np.any(~np.isfinite(counts)) or np.any(counts < 0):
        raise ValueError("Popularity counts must be finite and nonnegative")
    values = np.log1p(counts)
    return (values / max(float(values.max(initial=0)), 1.0)).astype(np.float32)


def top_k(scores, movie_ids, seen, k):
    """Exact top-K: descending finite score, then ascending movie ID.

    Partitioning bounds sort work without letting arbitrary boundary ties decide
    membership. Catalog IDs must be strictly ascending, unique positive integers.
    """
    scores = np.asarray(scores)
    movie_ids = np.asarray(movie_ids)
    if type(k) is not int or k < 1:
        raise ValueError("K must be positive")
    if scores.shape != movie_ids.shape or movie_ids.ndim != 1:
        raise ValueError("Scores and catalog must be matching vectors")
    if np.any(movie_ids <= 0) or np.any(np.diff(movie_ids) <= 0):
        raise ValueError("Catalog IDs must be positive and strictly ascending")
    if not np.isfinite(scores).all():
        raise ValueError("Scores must be finite, including before seen masking")
    valid = np.ones(len(movie_ids), dtype=bool)
    if len(seen):
        indices, known = lookup_ids(seen, movie_ids)
        if not known.all():
            raise ValueError("Seen history contains an item outside the historical catalog")
        valid[indices] = False
    eligible = np.flatnonzero(valid)
    take = min(k, len(eligible))
    if not take:
        return []
    values = scores[eligible]
    threshold = np.partition(values, len(values) - take)[len(values) - take]
    better = eligible[values > threshold]
    tied = eligible[values == threshold][:take - len(better)]
    selected = np.concatenate((better, tied))
    order = np.lexsort((movie_ids[selected], -scores[selected]))
    return movie_ids[selected[order]].astype(int).tolist()


@dataclass
class ItemCosine:
    item_ids: np.ndarray
    anchor_ids: np.ndarray
    neighbor_indices: np.ndarray
    neighbor_weights: np.ndarray
    training_positive_rows: int

    @classmethod
    def fit(cls, positive_pairs, item_ids, reference_items, max_neighbors):
        """Binary item cosine to popular reference items, never a full I x I grid."""
        pairs = np.asarray(positive_pairs, dtype=np.int64)
        users, user_index = np.unique(pairs[:, 0], return_inverse=True)
        item_index, known = lookup_ids(pairs[:, 1], item_ids)
        if not known.all():
            raise ValueError("Positive fitting pairs must be inside the fitting catalog")
        matrix = sparse.csr_matrix((np.ones(len(pairs), dtype=np.float32), (user_index, item_index)),
                                   shape=(len(users), len(item_ids)))
        if matrix.data.max(initial=0) > 1:
            raise ValueError("Positive fitting pairs must be unique")
        support = np.asarray(matrix.sum(axis=0)).ravel()
        anchor_index = np.lexsort((item_ids, -support))[:min(reference_items, np.count_nonzero(support))]
        # Keep reference IDs sorted so vocabulary alignment remains deterministic.
        anchor_index.sort()
        if not len(anchor_index):
            raise ValueError("Cosine fitting needs positive observations")
        cooccurrence = (matrix.T @ matrix[:, anchor_index]).toarray()
        denominator = np.sqrt(support[:, None] * support[anchor_index][None, :])
        cosine = np.divide(cooccurrence, denominator, out=np.zeros_like(cooccurrence), where=denominator > 0)
        cosine[anchor_index, np.arange(len(anchor_index))] = 0  # No self-neighbor.
        keep = min(max_neighbors, len(anchor_index))
        indices = np.empty((len(item_ids), keep), dtype=np.int32)
        weights = np.empty((len(item_ids), keep), dtype=np.float32)
        for row in range(len(item_ids)):
            order = np.lexsort((item_ids[anchor_index], -cosine[row]))[:keep]
            indices[row], weights[row] = order, cosine[row, order]
        return cls(np.asarray(item_ids), np.asarray(item_ids)[anchor_index], indices, weights, len(pairs))

    def weights_for_catalog(self, movie_ids, neighbors):
        if not 1 <= neighbors <= self.neighbor_weights.shape[1]:
            raise ValueError("Neighbor count exceeds fitted support")
        indices, known = lookup_ids(movie_ids, self.item_ids)
        rows = np.repeat(np.arange(len(movie_ids)), neighbors)
        cols = self.neighbor_indices[indices, :neighbors].ravel()
        values = (self.neighbor_weights[indices, :neighbors] * known[:, None]).ravel()
        return sparse.csr_matrix((values, (rows, cols)), shape=(len(movie_ids), len(self.anchor_ids)))

    def profiles(self, positive_histories):
        profiles = np.zeros((len(positive_histories), len(self.anchor_ids)), dtype=np.float32)
        for row, items in enumerate(positive_histories):
            if len(items):
                indices, known = lookup_ids(items, self.anchor_ids)
                profiles[row, indices[known]] = 1
        return profiles

    def save(self, path):
        np.savez_compressed(path, item_ids=self.item_ids, anchor_ids=self.anchor_ids,
            neighbor_indices=self.neighbor_indices, neighbor_weights=self.neighbor_weights,
            training_positive_rows=self.training_positive_rows)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(data['item_ids'], data['anchor_ids'], data['neighbor_indices'],
                       data['neighbor_weights'], int(data['training_positive_rows']))


class LogisticFactorization(nn.Module):
    """Biased ID matrix factorization, trained on positive/unknown contrasts."""

    def __init__(self, users, items, dimensions, prior):
        super().__init__()
        self.user = nn.Embedding(users, dimensions)
        self.item = nn.Embedding(items, dimensions)
        self.user_bias = nn.Embedding(users, 1)
        self.item_bias = nn.Embedding(items, 1)
        nn.init.normal_(self.user.weight, std=0.05)
        nn.init.normal_(self.item.weight, std=0.05)
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.item_bias.weight)
        self.register_buffer('intercept', torch.tensor(float(np.log(prior / (1 - prior)))))

    def forward(self, users, items):
        return ((self.user(users) * self.item(items)).sum(dim=1)
                + self.user_bias(users).squeeze(1) + self.item_bias(items).squeeze(1) + self.intercept)


@dataclass
class FittedMF:
    user_ids: np.ndarray
    item_ids: np.ndarray
    user_vectors: np.ndarray
    item_vectors: np.ndarray
    user_bias: np.ndarray
    item_bias: np.ndarray
    intercept: float
    positive_item_ids: np.ndarray

    @classmethod
    def fit(cls, pairs, dimensions, config):
        pairs = np.asarray(pairs, dtype=np.int64)
        if len(pairs) == 0 or not np.isin(pairs[:, 2], [0, 1]).all():
            raise ValueError("Training requires nonempty binary target pairs")
        prior = float(pairs[:, 2].mean())
        if not 0 < prior < 1:
            raise ValueError("Training requires positive and sampled unknown examples")
        torch.set_num_threads(config['torch_threads'])
        torch.manual_seed(config['seed'])
        torch.use_deterministic_algorithms(True)
        user_ids, users = np.unique(pairs[:, 0], return_inverse=True)
        item_ids, items = np.unique(pairs[:, 1], return_inverse=True)
        model = LogisticFactorization(len(user_ids), len(item_ids), dimensions, prior)
        optimizer = torch.optim.Adam(model.parameters(), lr=config['mf_learning_rate'],
                                     weight_decay=config['mf_weight_decay'])
        user_tensor = torch.from_numpy(users)
        item_tensor = torch.from_numpy(items)
        targets = torch.tensor(pairs[:, 2], dtype=torch.float32)
        generator = torch.Generator().manual_seed(config['seed'])
        losses = []
        for epoch in range(config['mf_epochs']):
            order = torch.randperm(len(pairs), generator=generator)
            total = 0.0
            model.train()
            for start in range(0, len(order), config['mf_batch_size']):
                batch = order[start:start + config['mf_batch_size']]
                optimizer.zero_grad(set_to_none=True)
                logits = model(user_tensor[batch], item_tensor[batch])
                loss = nn.functional.binary_cross_entropy_with_logits(logits, targets[batch])
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite training loss")
                loss.backward()
                optimizer.step()
                total += float(loss.detach()) * len(batch)
            losses.append(total / len(pairs))
            print(f'MF dimensions={dimensions}, epoch={epoch + 1}, contrast BCE={losses[-1]:.6f}', flush=True)
        def array(tensor):
            return tensor.detach().cpu().numpy().copy()
        fitted = cls(user_ids, item_ids, array(model.user.weight), array(model.item.weight),
                     array(model.user_bias.weight).ravel(), array(model.item_bias.weight).ravel(),
                     float(model.intercept), np.unique(pairs[pairs[:, 2] == 1, 1]))
        return fitted, losses

    def score(self, user_ids, movie_ids, popularity, weight):
        users, known_users = lookup_ids(user_ids, self.user_ids)
        items, known_items = lookup_ids(movie_ids, self.item_ids)
        logits = (self.user_vectors[users] @ self.item_vectors[items].T
                  + self.user_bias[users, None] + self.item_bias[items][None, :] + self.intercept)
        known_pairs = known_users[:, None] & known_items[None, :]
        # Same score scale for every pair. Unknown IDs get the fixed fitting
        # intercept, then the same popularity mixture (not raw popularity).
        logits = np.where(known_pairs, logits, self.intercept)
        return weight * expit(logits) + (1 - weight) * popularity[None, :]

    def save(self, path):
        np.savez_compressed(path, **vars(self))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            values = {key: data[key] for key in data.files}
        values['intercept'] = float(values['intercept'])
        return cls(**values)

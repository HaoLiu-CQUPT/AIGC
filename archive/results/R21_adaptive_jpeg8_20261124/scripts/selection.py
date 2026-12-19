import torch
from torch import nn
import torch.nn.functional as functional

from r07_common import CFG

QUALITIES = tuple(range(75, 39, -1))
FIXED = tuple(QUALITIES.index(quality) for quality in CFG['fixed_qualities'])
NOVEL = tuple(index for index in range(len(QUALITIES)) if index not in FIXED)


def gather(features, picks):
    return features.gather(1, picks.unsqueeze(-1).expand(-1, -1, features.shape[-1]))


def choose(scores, sample=False, generator=None):
    if not sample:
        return scores.argsort(dim=1, descending=True, stable=True)[:, :8].sort(1).values, None
    chosen = torch.zeros_like(scores, dtype=torch.bool)
    log_prob = torch.zeros_like(scores[:, 0])
    picks = []
    for _ in range(8):
        normalized = scores.masked_fill(chosen, -torch.inf).log_softmax(1)
        pick = torch.multinomial(normalized.detach().exp(), 1, generator=generator)
        log_prob = log_prob + normalized.gather(1, pick).flatten()
        chosen = chosen.scatter(1, pick, True)
        picks.append(pick)
    return torch.cat(picks, dim=1).sort(1).values, log_prob


def policy_loss(log_prob, cost):
    cost = cost.detach()
    baseline = (cost.sum()-cost)/(cost.numel()-1) if cost.numel() > 1 else 0
    return ((cost-baseline)*log_prob).mean()


class AdaptiveConv(nn.Module):
    def __init__(self, dimension, variant):
        super().__init__()
        self.variant = variant
        self.P = nn.Sequential(nn.Linear(dimension, 32), nn.ReLU())
        self.E_J = nn.Sequential(nn.Linear(64, 16), nn.ReLU())
        nn.Linear(64, 16)
        self.quality_embedding = nn.Linear(1, 32)
        self.tcn = nn.Sequential(nn.Conv1d(32, 32, 3, padding=1), nn.ReLU())
        nn.Conv1d(32, 32, 3, padding=1)
        self.fusion_mlp = nn.Sequential(nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))
        if variant != 'fixed':
            width = (2*dimension+1) if variant == 'feature_first' else 4
            self.selector = nn.Sequential(nn.Linear(width, 32), nn.ReLU(), nn.Linear(32, 1))

    def select(self, original, candidates=None, light=None, sample=False, generator=None):
        if self.variant == 'fixed':
            return torch.tensor(FIXED, device=original.device).expand(len(original), -1), None
        if self.variant == 'feature_first':
            coordinate = torch.arange(36, device=original.device, dtype=original.dtype)/35
            inputs = torch.cat((candidates, candidates-original[:, None],
                                coordinate[None, :, None].expand(len(original), -1, -1)), dim=-1)
        else:
            assert candidates is None and light is not None and light.shape == (len(original), 36, 4)
            inputs = light
        return choose(self.selector(inputs).squeeze(-1), sample, generator)

    def classify(self, original, selected, picks):
        assert selected.shape[:2] == picks.shape == (len(original), 8)
        projected = self.P(torch.cat((original[:, None], selected), dim=1))
        delta = projected[:, 1:] - projected[:, :1]
        coordinate = picks.to(delta.dtype).unsqueeze(-1)/35
        sequence = delta+self.quality_embedding(coordinate)
        encoded = self.tcn(sequence.transpose(1, 2)).mean(-1)
        jpeg_relation = self.E_J(torch.cat((projected[:, 0], encoded), dim=1))
        relation = torch.cat((jpeg_relation, torch.zeros_like(jpeg_relation)), dim=1)
        return self.fusion_mlp(relation).flatten(), relation


def supervised_contrast(relation, labels):
    vectors = functional.normalize(relation, dim=1, eps=1e-6)
    similarity = vectors@vectors.T / CFG['supcon_temperature']
    diagonal = torch.eye(len(labels), dtype=torch.bool, device=labels.device)
    positive = (labels[:, None] == labels[None, :]) & ~diagonal
    counts = positive.sum(1)
    if not (counts > 0).any():
        return relation.sum()*0
    similarity = similarity.masked_fill(diagonal, -1e9)
    normalized = similarity - similarity.logsumexp(1, keepdim=True)
    return -((normalized*positive).sum(1)/counts.clamp_min(1))[counts > 0].mean()

"""R37 的内容组采样、单轮训练和验证集选模规则。"""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from . import config


def grouped_batches(indices, groups, rng):
    """每轮打乱一次，同一内容组在一个 batch 内最多出现一次。"""
    pending = rng.permutation(indices).tolist()
    while pending:
        deferred, batch, seen = [], [], set()
        for index in pending:
            group = groups[index]
            if group in seen:
                deferred.append(index)
                continue
            batch.append(index)
            seen.add(group)
            if len(batch) == config.BATCH_SIZE:
                yield batch
                batch, seen = [], set()
        if batch:
            yield batch
        pending = deferred


def supervised_contrast(relation, labels):
    """同标签且非自身的样本为正对，无正对的锚点不参与均值。"""
    vectors = F.normalize(relation, dim=1, eps=1e-6)
    similarity = vectors @ vectors.T / config.TEMPERATURE
    diagonal = torch.eye(len(labels), dtype=torch.bool, device=labels.device)
    positive = (labels[:, None] == labels[None, :]) & ~diagonal
    counts = positive.sum(dim=1)
    if not (counts > 0).any():
        return relation.sum() * 0

    similarity = similarity.masked_fill(diagonal, -1e9)
    log_prob = similarity - similarity.logsumexp(dim=1, keepdim=True)
    loss = -(log_prob * positive).sum(dim=1) / counts.clamp_min(1)
    return loss[counts > 0].mean()


def make_optimizer(model):
    return torch.optim.Adam(
        model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY
    )


def contrast_weight(epoch):
    """epoch 从 1 开始，第 31 轮达到最大权重。"""
    if epoch < 1:
        raise ValueError("Epochs start at 1")
    return config.SUPCON_MAX * min(1.0, (epoch - 1) / config.RAMP_EPOCHS)


def train_epoch(model, optimizer, batches, epoch):
    """每批输入标准化特征、固定训练档位和 0/1 标签。只更新响应模型。"""
    model.train()
    weight = contrast_weight(epoch)
    totals, count = None, 0
    for features, qualities, labels in batches:
        optimizer.zero_grad(set_to_none=True)
        logits, relation = model(features.detach(), qualities)
        bce = F.binary_cross_entropy_with_logits(logits, labels.float())
        contrast = supervised_contrast(relation, labels)
        loss = bce + weight * contrast
        loss.backward()
        optimizer.step()

        batch = torch.stack((bce, contrast, loss)).detach().double() * len(labels)
        totals = batch if totals is None else totals + batch
        count += len(labels)
    if count == 0:
        raise ValueError("Empty training epoch")
    return dict(zip(("BCE", "SupCon", "total"), (totals / count).tolist()))


@dataclass
class ValidationSelection:
    """固定验证集上最大化 BACC。并列时优先较低 BCE，再保留较早轮次。"""

    best_rank: int = -1
    best_bce: float = float("inf")
    stale: int = 0

    def update(self, metrics, bce):
        """返回本轮是否保存权重。只有 BACC 严格提高才重置早停计数。"""
        # BACC 乘以固定的 2 * real_n * fake_n，避免浮点并列误差。
        rank = metrics["TN"] * metrics["fake_n"] + metrics["TP"] * metrics["real_n"]
        improved = rank > self.best_rank
        self.stale = 0 if improved else self.stale + 1
        save = improved or (rank == self.best_rank and bce < self.best_bce)
        if save:
            self.best_rank, self.best_bce = rank, bce
        return save

    @property
    def should_stop(self):
        return self.stale >= config.PATIENCE

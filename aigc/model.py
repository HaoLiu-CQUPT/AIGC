"""从标准化的冻结鉴伪器特征预测判假 logit。"""

import torch
from torch import Tensor, nn


class JPEGResponse(nn.Module):
    """R37 使用的 AdaptiveConv 固定分支，沿用历史 state_dict 的键名。"""

    def __init__(self, dimension: int):
        super().__init__()
        self.P = nn.Sequential(nn.Linear(dimension, 32), nn.ReLU())
        self.E_J = nn.Sequential(nn.Linear(64, 16), nn.ReLU())
        # 旧实现初始化了两个未注册的层。保留随机数消耗以复现同 seed 的权重。
        nn.Linear(64, 16)
        self.quality_embedding = nn.Linear(1, 32)
        self.tcn = nn.Sequential(nn.Conv1d(32, 32, 3, padding=1), nn.ReLU())
        nn.Conv1d(32, 32, 3, padding=1)
        self.fusion_mlp = nn.Sequential(nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, features: Tensor, qualities: Tensor) -> tuple[Tensor, Tensor]:
        """输入 [B, 9, D] 的原图及八档特征和 [B, 8] 的实际 Q 值。

        返回 [B] 的判假 logit 和 [B, 32] 的关系向量。
        """
        if features.ndim != 3 or features.shape[1] != 9 or qualities.shape != (len(features), 8):
            raise ValueError("Expected features [B, 9, D] and qualities [B, 8]")

        # 模块 A。共享投影后做差，以实际质量编码每个位置。
        projected = self.P(features)
        delta = projected[:, 1:] - projected[:, :1]
        # Q 可能大于 75，先转换类型，防止 uint8 减法下溢。
        position = (75 - qualities.to(projected)) / 35
        sequence = delta + self.quality_embedding(position.unsqueeze(-1))
        encoded = self.tcn(sequence.transpose(1, 2)).mean(dim=-1)
        jpeg = self.E_J(torch.cat((projected[:, 0], encoded), dim=1))

        # 模块 B。R37 关闭 VAE 分支，保留零占位以兼容旧融合层。
        relation = torch.cat((jpeg, torch.zeros_like(jpeg)), dim=1)
        return self.fusion_mlp(relation).flatten(), relation

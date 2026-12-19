import torch
import torch.nn.functional as F

from r07_common import CFG
from r07_model import Model


def settings(variant):
    scaler, name = variant.split('_', 1)
    return scaler, name, CFG['ablations'].get(name, {})


class AblationModel(Model):
    def __init__(self, dimension, variant, qualities):
        super().__init__(dimension, CFG['baseline'], qualities)
        _, _, change = settings(variant)
        self.pixel = change.get('pixel', False)
        if 'coordinate' in change:
            positions = self.quality_positions.new_tensor(CFG['normalized_positions'][change['coordinate']])
            self.quality_positions.copy_(positions.reshape(1,-1,1))
        if change.get('quality'):
            original = self.quality_positions.flatten()
            gaps = (original[1:] - original[:-1]) * original.new_tensor(CFG['quality_gap_multipliers'])
            self.quality_positions.copy_(torch.cat([original[:1], original[0] + gaps.cumsum(0)]).view(1,-1,1))
        self.alpha = torch.nn.Parameter(torch.tensor(change['alpha'])) if 'alpha' in change else None
        if 'depth' in change:
            depth, kernel = change['depth'], change['kernel']
            layers = []
            for index in range(depth):
                convolution = (self.tcn[2*index] if kernel == 3 and index < 2 else
                               torch.nn.Conv1d(32, 32, kernel, padding=kernel//2))
                layers.extend([convolution, torch.nn.ReLU()])
            self.tcn = torch.nn.Sequential(*layers)

    def forward(self, features, mute_jpeg=False):
        z = self.P(features)
        sequence = z[:, 1:] if self.pixel else z[:, 1:] - z[:, :1]
        inputs = sequence + self.quality_embedding(self.quality_positions)
        encoded = self.tcn(inputs.transpose(1,2)).mean(-1)
        if mute_jpeg:
            encoded = torch.zeros_like(encoded)
        elif self.alpha is not None:
            encoded = self.alpha * encoded
        relation = self.E_J(torch.cat([z[:, 0], encoded], 1))
        rep = torch.cat([relation, torch.zeros_like(relation)], 1)
        return self.fusion_mlp(rep).flatten(), rep, F.normalize(z,p=2,dim=-1,eps=1e-6)

    def diagnostics(self):
        with torch.no_grad():
            embeddings = self.quality_embedding(self.quality_positions)[0]
            return dict(alpha=None if self.alpha is None else self.alpha.item(),
                        rho=self.quality_positions.flatten().tolist(),
                        adjacent_embedding_l2=(embeddings[1:] - embeddings[:-1]).norm(dim=1).tolist())

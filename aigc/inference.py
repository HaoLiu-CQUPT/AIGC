"""把冻结鉴伪器、逐图选档和响应模型串联起来。"""

import numpy as np
import torch

from .config import Detector
from .model import JPEGResponse
from .quality import select_qualities


def _probability(logits):
    return np.exp(-np.logaddexp(0.0, -np.asarray(logits, dtype=np.float64)))


@torch.inference_mode()
def predict_batch(model: JPEGResponse, detector: Detector, original_logits,
                  original_features, encode_jpeg, scaler):
    """接收原头 logit [B] 和未标准化的原图特征 [B, D]，返回 logit、起点和档位。

    encode_jpeg(rows, qualities) 按行从原图独立压缩并调用同一冻结鉴伪器，
    返回 NumPy 数组 (原头 logit [N], 头前特征 [N, D])。scaler 来自开发侧。
    """
    original = np.asarray(original_features)
    initial = _probability(original_logits)
    count = len(original)
    if original.shape != (count, detector.dimension) or initial.shape != (count,) or not count:
        raise ValueError("Expected a nonempty batch with logits [B] and features [B, D]")

    # 探测与最终分类复用同一批的 (图像序号, Q) 前向结果。
    cache = {}

    def request(rows, qualities):
        keys = list(zip(rows, qualities))
        missing = [key for key in dict.fromkeys(keys) if key not in cache]
        if missing:
            indices, q = np.asarray(missing, dtype=np.int64).T
            logits, features = encode_jpeg(indices, q)
            if logits.shape != (len(q),) or features.shape != (len(q), detector.dimension):
                raise ValueError("Unexpected frozen detector output shape")
            cache.update(zip(missing, zip(_probability(logits), features)))
        return [cache[key] for key in keys]

    def measure(rows, q):
        scores = [score for score, _ in request(rows, q)]
        return np.abs(np.asarray(scores) - initial[rows])

    starts, grid = select_qualities(count, measure, detector)
    chosen = request(np.repeat(np.arange(count), 8), grid.ravel())
    jpeg = np.stack([feature for _, feature in chosen]).reshape(count, 8, -1)
    views = np.concatenate((original[:, None], jpeg), axis=1)
    scaled = scaler.transform(views.reshape(-1, detector.dimension)).reshape(views.shape)

    model.eval()
    parameter = next(model.parameters())
    features = torch.as_tensor(scaled, dtype=parameter.dtype, device=parameter.device)
    logits, _ = model(features, torch.as_tensor(grid, device=parameter.device))
    return logits.cpu().numpy(), starts, grid

"""R37 开发侧已确定的参数。外部数据不参与设定。"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Detector:
    dimension: int       # 冻结鉴伪器的头前特征维数
    threshold: float     # 原分类头判假概率变化阈值 d
    start: int           # 训练、验证及外测搜索失败时使用的起点 Q


DETECTORS = {
    "dda": Detector(1024, 0.10, 34),
    "univfd": Detector(768, 0.25, 11),
    "rine4": Detector(1024, 0.20, 14),
    "fatformer": Detector(3072, 0.0975, 93),
    "c2pclip": Detector(768, 0.12, 9),
}
ANCHORS = (99, 75, 50, 25, 8)
SEEDS = (20261014, 20261015, 20261016)
BATCH_SIZE = 64
MAX_EPOCHS = 500
PATIENCE = 30
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.01
TEMPERATURE = 0.1
SUPCON_MAX = 0.1
RAMP_EPOCHS = 30

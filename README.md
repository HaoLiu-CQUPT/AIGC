# 多质量 JPEG 响应建模与 AIGC 图像鉴伪

一张图经过不同质量的 JPEG 压缩后，冻结鉴伪器的特征会怎样变化？我们用一维卷积编码这种变化，再结合原图特征预测真假。研究目标是在多个冻结鉴伪器和外部数据集上，检验这种方法相对原图原分类头的表现。

**先看 [模型结构](aigc/model.py)，再看 [一批图像如何完成预测](aigc/inference.py)。** 主目录整理了 R37 的八档 JPEG 方法。早期基线、消融和后续诊断按研究问题收录在 [实验索引](archive/results/README.md)。

## 一张图如何得到分数

1. **选档**　冻结鉴伪器输出原图和不同 JPEG 视图的判假概率。外测时，[选档函数](aigc/quality.py) 查找概率绝对变化首次被观测到大于 `d` 的质量，从该档到 Q1 取八档。训练和验证使用各鉴伪器预先确定的固定档位。
2. **提取响应**　原图和八张 JPEG 视图经过同一个冻结鉴伪器。把九组标准化特征投影到 32 维，每档减去原图投影，加入质量位置编码，再沿质量轴做一维卷积和平均池化。
3. **融合判别**　将序列特征与原图投影融合，MLP 输出判假 logit。标签 0 为真、1 为假，严格按 `logit > 0` 判假，等价于 `p_fake > 0.5`。选档阈值 `d` 只控制压缩质量。

| 想看什么 | 文件 | 入口 |
| --- | --- | --- |
| 响应提取与融合 | [model.py](aigc/model.py) | `JPEGResponse.forward` |
| 冻结鉴伪器、缓存与推理 | [inference.py](aigc/inference.py) | `predict_batch` |
| 八档采样与回退 | [quality.py](aigc/quality.py) | `select_qualities` |
| 分组采样、联合损失与选模 | [training.py](aigc/training.py) | `train_epoch`、`ValidationSelection` |
| 逐生成器、宏平均和汇总指标 | [metrics.py](aigc/metrics.py) | `by_generator` |
| 五种鉴伪器的参数与训练设置 | [config.py](aigc/config.py) | `DETECTORS` |

## 快速检查

在仓库根目录使用 Python 3.10 或更高版本。[选档示例](demo.py) 只需要 NumPy。

```bash
python -m pip install numpy
python demo.py
```

示例中，第一条曲线从 Q60 开始越线。第二条没有越线，第三条仅在 Q88 越线，探测锚点恰好没有覆盖它。后两条都回退到 DDA 的 Q34。这说明稀疏探测可能漏掉非单调曲线的短峰。

安装其余依赖后，可在 CPU 上用合成输入运行[对照测试](tests/test_reference.py)。

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## 训练与评估边界

每个鉴伪器单独训练一套响应模块，骨干、已有适配器及原分类头保持冻结。R37 的训练目标为 `BCE + λ × SupCon`，其中 `λ = 0.1 × min(1, (epoch − 1) / 30)`。按 DDA 验证集最高 BACC 选权重，并列时优先较低 BCE，再取较早轮次。外测使用冻结权重，与同一鉴伪器的原图原头和 R05 完整框架做配对比较。

主包从头前特征和原头分数接入。真实评测还需要对应的鉴伪器、数据、开发侧标准化器和训练权重。仓库不含这些资源。完整的数据处理、训练调度、检查点与外测流程见 [R37 原实验](archive/results/R37_R29_per_detector_d_20261214) 和 [历史代码导读](archive/README.md)。合成测试仅验证实现行为。

# AIGC 图像鉴伪 · 多质量 JPEG 响应建模

同一张图在不同 JPEG 质量下，鉴伪器的特征和判假概率会怎样变化？这个项目研究能否利用这些变化，改善冻结鉴伪器在外部数据集上的表现。每种鉴伪器保留原有骨干、适配器和分类头，单独训练响应提取与融合模块，再将同一组权重用于不同测试集。

**建议从 [R37 实验设计](results/R37_R29_per_detector_d_20261214/protocol.md) 开始。** 想先看网络结构，可以直接读 [`AdaptiveConv.classify`](results/R21_adaptive_jpeg8_20261124/scripts/selection.py)。R37 复用了 R21 的网络实现，选取 JPEG 质量档位的逻辑则在 R37 中。

## 跟着一张图读 R37

| 步骤 | 代码入口 | 关注点 |
| --- | --- | --- |
| 1. 获取原图响应 | [shared.py](results/R37_R29_per_detector_d_20261214/scripts/shared.py) · [data.py](results/R21_adaptive_jpeg8_20261124/scripts/data.py) | 用冻结鉴伪器读取原图和 JPEG 视图，保留原头分数与分类头前的特征。 |
| 2. 选取八档质量 | [crossing.py](results/R37_R29_per_detector_d_20261214/scripts/crossing.py) · [evaluate.py](results/R37_R29_per_detector_d_20261214/scripts/evaluate.py) | 外测时，按图寻找判假概率变化超过阈值的质量起点，从起点到 Q1 取八档。 |
| 3. 编码与融合 | [selection.py](results/R21_adaptive_jpeg8_20261124/scripts/selection.py) | 原图与各档特征共享投影层。先做差，再加质量位置编码，经一维卷积和均值池化得到序列特征。与原图投影融合后，MLP 输出判假 logit。 |
| 4. 训练与选模 | [train.py](results/R37_R29_per_detector_d_20261214/scripts/train.py) · [config.json](results/R37_R29_per_detector_d_20261214/config.json) | 训练和验证使用各鉴伪器固定的八档。联合优化二元交叉熵与监督对比损失，根据验证集 BACC 选权重。 |
| 5. 冻结后评测 | [external_adaptive.py](results/R37_R29_per_detector_d_20261214/scripts/external_adaptive.py) · [external_report.py](results/R37_R29_per_detector_d_20261214/scripts/external_report.py) | 复用选定权重，在共同有效样本上与原图原头及旧框架做配对比较。 |

### 两个阈值各自控制什么

- **选档阈值 `d`** 控制从哪一档 JPEG 开始。对每个质量 `q`，计算原分类头判假概率的绝对变化 `Δ(q) = |p_fake(JPEG_q) − p_fake(原图)|`。R37 在外测时先探测 Q99、75、50、25、8，出现 `Δ(q) > d` 后在区间内二分细查。没有探测到越线时，回退到训练时的起点。非单调的短峰可能漏检。
- **判假阈值 0.5** 决定最终类别。0 为真，1 为假，分数越高越假。R37 采用严格的 `p_fake > 0.5`，二元 logit 对应 `score > 0`。历史 R05 的开发集 FPR 5% 校准结果需单独解读。

### 不需要数据或 GPU 的示例

在仓库根目录运行以下命令。示例直接调用 R37 的选档函数，只依赖 NumPy。

```bash
python -m pip install numpy
python examples/jpeg_selection.py
```

[示例](examples/jpeg_selection.py) 使用三条合成曲线。第一条在 Q60 越线，第二条始终没有越线，第三条只有 Q88 越线。逐档扫描能找到 Q88，粗探测会漏掉它。后两条因此都使用配置中的 DDA 回退起点 Q34。输出中的 0 表示未找到越线点。这组数据仅用于检查选档逻辑。

## 实验脉络

| 研究问题 | 代表代码 |
| --- | --- |
| 如何融合原图、单档 JPEG 与 VAE 重建响应？ | [R04 结构对照](results/R04_framework_factorial_20261023/protocol.md) · [R05 原完整框架](results/R05_dda_training_scale_20261026/scripts/r05_model.py) |
| 多质量序列、对比损失和卷积结构如何实现？ | [R07 十二档模型](results/R07_multijpeg_contrastive_20261103/scripts/r07_model.py) · [R17 八档消融](results/R17_tcn8_controlled_ablation_20261118/protocol.md) |
| 如何确定每张图的 JPEG 质量档位？ | [R21 选档器](results/R21_adaptive_jpeg8_20261124/protocol.md) · [R29 概率越线](results/R29_jpeg_probability_crossing_20261202/protocol.md) · [R37 分鉴伪器阈值](results/R37_R29_per_detector_d_20261214/protocol.md) |
| 预处理、数据增强和原图特征能解释多少差异？ | [R35 增强对照](results/R35_R29_prejpeg_augmentation_20261209/protocol.md) · [R36 开发侧选档](results/R36_native_fixed8_aug_20261211/protocol.md) · [R38 原图分类头对照](results/R38_JPEG_transfer_raw_control_20261214/scripts/heads.py) |
| 如何分析概率曲线、高斯滤波和重建响应？ | [J04 逐档扫描](results/J04_probability_response_99Q_20261215/scripts/sweep04.py) · [J06 重建与 JPEG](results/J06_Gaussian_VAE_JPEG_20261217/scripts/score06.py) · [J07 高斯核对照](results/J07_gaussian_kernel_sweep_20261218/scripts/vae07.py) |

## 评估与复现范围

- 在 R37 中，DDA 开发数据按内容组隔离。代码要求训练 50,000 张、验证 5,000 张，三个种子。对比项权重为 `0.1 × min(1, (epoch − 1) / 30)`。验证集 BACC 相同时优先选 BCE 较低的权重，再保留较早轮次。外部测试不参与选模。
- [指标实现](results/R21_adaptive_jpeg8_20261124/scripts/statistics_r21.py) 包括 AUC、ACC、BACC、TNR、TPR、FPR、precision、F1 和 TN/FP/FN/TP。BACC 为 TNR 与 TPR 的均值。按生成器等权平均的 MACRO 和合并样本的 ALL 分开计算。AIGCDetectBenchmark 是已见基准。
- `results/` 保留实验原目录名，便于追踪跨版本引用。各目录的 `scripts/` 放实现，`config.json` 和 `protocol.md` 在可用时保留。根目录主要是早期基线和分析代码。各版协议记录当时的实验设计，不能据此推断实验完成状态或性能增益。
- 这是供审阅的源码快照。完整实验依赖 Linux、CUDA、PyTorch 及相应鉴伪器环境，还需原始数据、官方模型及权重、划分清单、特征缓存和历史校验文件。仓库未附带这些资源，也未包含服务器登录或同步工具。部分脚本在导入时就会校验上游文件。
- 机器路径和设备标识已替换为示例值，如 `/srv/aigc` 和 `/home/researcher`。迁移实验时需配置实际路径，按依赖顺序准备上游产物并重新生成对应校验清单。原有哈希用于追溯历史版本，不能直接验证改过路径的文件。

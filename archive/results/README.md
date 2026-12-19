# 历史实验索引

[返回主包](../../README.md) · [R37 实验协议](R37_R29_per_detector_d_20261214/protocol.md) · [旧版代码导读](../README.md)

目录保留实验时间和编号，便于跟踪跨实验引用。优先阅读各目录的 `protocol.md`、`config.json` 和 `scripts/`。下表用于定位代码，实验完成情况与性能需查相应的实际运行记录。

| 研究问题 | 代码与协议 |
| --- | --- |
| 数据、原分类头与早期融合 | [E00 数据审计](E00_baseline_data_audit_20261014) · [E01 原头](E01_dda_author_no_generation_jpeg_20261014) · [E03 融合器](E03_dda_author_fuser_comparison_20261014) · [A01 基准](A01_aigc_official_full_test_20261020) |
| 学习式响应是否有效 | [R00 响应 MLP](R00_learned_response_mlp_20261017) · [R01 跨鉴伪器](R01_cross_detector_old_vs_learned_20261017) · [R02 等特征对照](R02_same_feature_architecture_20261018) · [R03 分类头对照](R03_content_disjoint_logo_head_vs_reference_20261018) |
| 旧框架、训练量与选模 | [R04 框架消融](R04_framework_factorial_20261023) · [R05 完整框架](R05_dda_training_scale_20261026) · [R06 固定 0.5](R06_fixed05_bacc_selection_20261103) |
| 多档序列与跨鉴伪器迁移 | [R07 十二档](R07_multijpeg_contrastive_20261103) · [R07 外测](R07_A01_external_comparison_20261104) · [R08 CLIP 系列](R08_clip_detectors_comparison_20261104) · [R09 DDA 与 NPR](R09_dda_npr_r07_extension_20261105) · [R10 GenImage](R10_GenImage_frozen_comparison_20261105) |
| VAE、对比损失与标准化 | [R11 消融](R11_controlled_ablation_20261109_v2) · [R12 扩展](R12_a01_full_ablation_extension_20261110) · [R13 去 VAE](R13_a01_no_vae_supcon_20261110) · [R14 指标](R14_a01_genimage_six_metrics) · [R15 Synthbuster](R15_synthbuster_frozen_comparison_20261113) · [R16 标准化](R16_active_view_scaler_20261117) |
| 八档 TCN 与位置编码 | [R17 卷积消融](R17_tcn8_controlled_ablation_20261118) · [R18 Synthbuster](R18_R17_Synthbuster_20261119) · [R19 Chameleon](R19_R17_Chameleon_20261120) · [R20 质量坐标](R20_normalized_quality_coordinates_20261123) |
| 自适应选档与替换 | [R21 选档器与共享网络](R21_adaptive_jpeg8_20261124) · [R22 单档替换](R22_one_swap_diagnostic_20261127) · [R23 特征选择](R23_feature_swap_selector_20261127) · [R24 注意力](R24_quality_attention_swap_20261127) |
| 选档迁移与距离 | [R25 AIGIBench](R25_AIGIBench_R21_frozen_20261129) · [R26 双基准](R26_R21_Synthbuster_Chameleon_20261129) · [R27 特征距离](R27_greedy_feature_distance_jpeg8_20261130) · [R28 固定档位迁移](R28_DDA_to_RINE_fixed8_20261201) |
| 概率越线与固定档位 | [R29 越线搜索](R29_jpeg_probability_crossing_20261202) · [R30 三基准](R30_R29_three_external_20261204) · [R31 双基准](R31_R29_Synthbuster_Chameleon_20261206) · [R32](R32_common_d_fixed_jpeg8_20261207) · [R33 共享阈值](R33_common_d_fixed_jpeg8_20261207) · [R34 回放](R34_R29_fixed_replay_20261209) |
| 训练增强与原图特征对照 | [R35 预处理增强](R35_R29_prejpeg_augmentation_20261209) · [R36 开发侧选阈值](R36_native_fixed8_aug_20261211) · [R37 各鉴伪器独立阈值](R37_R29_per_detector_d_20261214) · [R38 原图对照](R38_JPEG_transfer_raw_control_20261214) |
| JPEG 响应机制 | [J01 轨迹](J01_jpeg_quality_trajectory_20261026) · [J02 分数条件](J02_score_conditioned_jpeg_20261027) · [J03 原始特征](J03_raw_jpeg_mlp_10k_20261101) · [J04 逐档扫描](J04_probability_response_99Q_20261215) |
| 高斯滤波与重建 | [J05 高斯与 JPEG](J05_DDA_gaussian_JPEG_20261216) · [J06 VAE](J06_Gaussian_VAE_JPEG_20261217) · [J07 核尺寸](J07_gaussian_kernel_sweep_20261218) |

### 补充记录

- 基准与指标的早期版本见 [未见生成器](unseen_generator_20261008)、[A01 首版](A01_aigc_official_full_test_20261019) 和 [A01 指标补充](A01_metrics_supplement_20261021)。
- 跨鉴伪器及消融还保留了 [R09 外测](R09_A01_external_comparison_20261105) 和 [R11 首版](R11_controlled_ablation_20261109)。
- JPEG 响应分析另见 [J02 CLIP 补充](J02_clip_response_followup_20261130) 和 [全样本绘图](JPEG_response_full_samples_20261215)。

## 从主包追溯到原实验

- 网络和监督对比损失来自 [R21 selection.py](R21_adaptive_jpeg8_20261124/scripts/selection.py) 中的固定分支，R37 自行决定实际 JPEG 档位。
- 视图生成和分数缓存见 [R37 evaluate.py](R37_R29_per_detector_d_20261214/scripts/evaluate.py)，外部数据接入见 [external_sources.py](R37_R29_per_detector_d_20261214/scripts/external_sources.py)。
- 训练、验证与详细日志见 [R37 train.py](R37_R29_per_detector_d_20261214/scripts/train.py)，评测汇总见 [external_report.py](R37_R29_per_detector_d_20261214/scripts/external_report.py)。

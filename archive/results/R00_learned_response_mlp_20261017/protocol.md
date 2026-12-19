# R00 可学习响应提取器与独立 MLP 融合基线

预登记：2026-10-17，Asia/Shanghai。config.json 在任何本轮性能计算之前冻结，不用 smoke 成绩选层/配置，不按外折追改。依据 LEARNED_RESPONSE_ARCHITECTURE_V2_20261017.md；旧 L00 不执行。E00/E01/E03 只读。所有前向、训练、统计在 compute.example.invalid 用户 researcher 执行，本地只准备与同步。

共同 2,257 图 / 2,010 base ID、E00-v1-aligned、5 外折 / 4 内折、显式内容早停集、三个 seed 20261014/15/16 全报。363 张 Real 直接引用 E01 crop/Jcrop，R21 复用纯 PNG，没有生成侧 JPEG、重新 VAE、图像生成或新预处理。ID 和 base_id 一律字符串，以键关联。

固定作者 DDA strict checkpoint load，保留 LoRA 与原分类头；全部冻结。分类头前最终 normalized CLS (1024) 是唯一层和池化。核查服务端源码、checkpoint/backbone、LoRA state、预处理和输入图像/张量哈希。return_feature=True 同一次前向返回 h 与原分类头 logit，比较 E01 存档；头输入 hook 与 h、fc(h) 与返回 z 也必须一致，不增加 backbone 前向。logit 容差 atol=1e-4/rtol=1e-5，容许批次浮点差异，全部保存差异。先 smoke 查接口/finite/覆盖/一致性，输出纳入缓存。无可证明 embedding 缓存则最多 6,771 单图分支前向；按实际输入张量字节同一性去重。VAE 调用 0。

响应提取器 = 共享 Linear(1024,32)+ReLU 投影 P，加独立 E_J/E_R (Linear(64,16)+ReLU)。r=concat(E_J([P(hx),P(hJ)]),E_R([P(hx),P(hR)]))。独立融合器 Linear(32,16)+ReLU+Linear(16,1) 只能读取 r。联合优化 P/E_J/E_R/融合器，参数总数 35,425（投影 32,800，关系 2,080，融合 545）。不输入 z，不增加手工响应公式，不要求旧五维语义，不把 r 坐标视为独立因果证据。

四组同容量、同预算、从头训练：X_control=(hx,hx,hx)，JPEG_only=(hx,hJ,hx)，VAE_only=(hx,hx,hR)，Full_response=(hx,hJ,hR)。替代发生在训练与验证的所有阶段。每次 probe/inner refit/outer refit 独立拟合共享 StandardScaler，只用其训练行实际分支 h；未使用分支不参与 Scaler。每折所有可训练模块从头初始化，禁止全开发标签预训练响应模块。Adam lr=.001, weight_decay=.01，batch64，最多500 epoch，patience30, min_delta0；类别平衡 BCE，训练侧 n/(2*n_class)，不加家族权重。早停仅用冻结 fit/early_stop 内容组，Scaler 不见早停；丢弃 probe，完整内层训练从头 refit。外层用四内折最佳 epoch 中位数，半整数向上，在完整外层训练部分从头拟合；不见外折标签。不搜索模型、层或阈值。

阈值仅用该模型外层训练侧内层 OOF Real，E00 5%经验目标：sort(real)[n-1-floor(.05*n)]，score>threshold。score 为融合器 pre-sigmoid 输出，同时存概率。保存来源/校准样本/FP。B0 和 E01/E03 分数模型直接读取既有逐图 OOF/阈值作为独立历史对照，不重训历史实验，注明表示与容量不同。

报告逐生成器/宏/最差 AUC、逐折及合并 OOF、实际 FPR/Wilson 区间、召回/bAcc、错误转移、训练验证差距、尺度、参数、资源。2000 次 base-ID 成组配对 bootstrap，seed20261014，全部方法共用抽样及 Real multiplicities；固定 OOF 内容抽样区间不含重训或跨实验选择不确定性。三个 seed 全报，均值为指标平均非集成；消融按同 seed 配对。新表示跨模型坐标不自动具有共同语义。

保存全部 probe/inner/outer 模型、模块权重、Scaler、选 epoch/阈值来源、内外层预测、每折 r 及模型来源、输入特征缓存及全套来源哈希。没有独立校准或新盲测，仅开发证据；旧测试不读不选，完成后停止。完整文件哈希清单及关键产物同步本地。

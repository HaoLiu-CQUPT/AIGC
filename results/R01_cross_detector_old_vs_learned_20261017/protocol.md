# R01 跨鉴伪器的新旧架构对照预登记

2026-10-17（Asia/Shanghai）。完整任务协议以随附 R01_CROSS_DETECTOR_OLD_VS_LEARNED_PROMPT_20261017.md 为准；config.json 固定数值，本文件登记接口实现。先审计、锁定配置与训练代码，再smoke及缓存；不依据性能选层。所有实验计算在compute.example.invalid，本地只准备/传输/查看。

共同2257图、2010 base ID，569/561/560/567，共同5外折4内折及显式早停原文件不变。ID为字符串，按键关联。E01同视野crop/Jcrop直接使用。四路x/J80/R21/J80R21全复用，不VAE、不重编码，PNG不抹去来源JPEG历史。E00/E01/E03/R00全文件前后SHA256核验，其他旧目录stat清单，所有导入禁写pycache。

NPR原fc1输入512维，原生avgpool后flatten；UnivFD原fc输入768维，CLIP原encode_image路径；RINE官方返回聚合向量1024维，即完整head Sequential输入。RINE保留24层ln_2 CLS、proj1、softmax(alpha)按层加权、proj2和完整非线性head，不能当单一线性头或裸CLIP。每个模型以原前向pre-hook捕捉h并同时取得z和直接sigmoid；h送完整原头必须逐位等于原z。全部已加载参数冻结，模型eval，全float32，无autocast/TF32。RINE明确调用model.float()包含CLIP，历史CUDA CLIP可能fp16，因此不认证旧raw数值等价、不挪用旧raw。本轮四分支全部新取h/z，每模型不超过9028，总不超过27084，smoke纳入缓存，按实际张量字节去重。旧raw不是embedding，无从sigmoid逆推。

维度只由原源码接口确定，不按成绩选。各自RGB入口保持原实现，不新加EXIF转正；检查每图方向均缺失/1，异常即停止定位。NPR奇数边右/下各裁一像素、无resize、ImageNet归一化、batch1；UnivFD/RINE原CenterCrop224+CLIP归一化，无resize。保存完整权重/依赖、源码快照、loaded-state逐tensor、预处理及图像/像素/张量/h数组哈希。

旧C_full六维严格按完整协议公式，R和JR各固定C=1及5候选内层选C两版，均本轮重新拟合；不截断rho或去特征，不借E03三输入LR代替。独立B0raw/sigmoid/B0LR/BJ/GR/BJR全部本轮共同折/校准，LR decision_function为score、另存概率。LR固定seed20261014，结果是每个学习seed共用的确定性参照，不伪装独立3次seed重复。旧调参5配置，新学习模型1冻结配置，预算不同。

五学习条件R/JR full和X/JPEG/VAE消融从头拟合。共享P=Linear(d,32)+ReLU；E_J/E_T=Linear(64,16)+ReLU；r32；独立MLP32→16→1只读r。参数32*d+2657：NPR19041、UnivFD27233、RINE35425；检测器内同容量，跨检测器不声称等容量。联合训练所有新模块，完整鉴伪器冻结。Adam .001、wd .01、batch64、500epoch、patience30、min_delta0，三seed全报。每次独立Scaler仅fit部分实际三输入槽，不加未使用分支；训练类权重n/(2*n_class)，早停采用fit权重归一化损失。probe之后丢弃，在完整内层train从头重拟合；外层epoch取四选epoch中位数半整数向上，再从头训练。每模型保存模块/Scaler/轨迹、r和train/heldout角色、缓存/模型哈希。共2025次学习拟合，禁止外折追调。

阈值只用对应外层训练侧四内折OOF Real，5%次序统计量、严格score>threshold；保存逐图来源。逐生成器/宏/最差AUC、合并及逐折OOF、FPR/Wilson、逐生成器召回/bAcc、错误转移、训练验证差距、量纲与资源均报。配对2000次base-ID bootstrap直接复用可信R00/E03抽样，验证base顺序，所有方法/检测器/seed共享Real multiplicities。seed均值是指标均值非预测集成，区间不含重训/选择不确定性。

预设比较覆盖完整协议第六节1–6，另补Old_R−Old_JR以直接展示旧架构生成侧JPEG影响；固定/调参旧版均比较，主用调参版。跨三个固定检测器可给等权增量，但不外推检测器总体。即使同三视图仍改变h/s信息和容量，不归因于MLP本身或因果响应。保留Real/SD2.1退化，允许无提升。

完成保存全部模型缓存与报告、重载核验、完整哈希清单并同步。没有独立校准/盲测，不保证未来FPR；只开发证据。R01交付后停止，不跑外部池/后续实验。

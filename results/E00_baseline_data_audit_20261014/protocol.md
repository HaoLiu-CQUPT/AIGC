# E00 本轮基线与数据审计：冻结开发协议 v1

登记日期：2026-10-14（Asia/Shanghai）。依据 `MEETING_EXPERIMENT_ROADMAP_20261014.md` 第4节；历史 handoff/blocked 仅用于定位路径。E00仅查阅、清点、哈希与登记划分，未训练、未前向、未生成图像、未计算性能或启动后续实验。历史文件只读，新增文件全部位于本目录。

## 1. 共同数据、内容分组与冻结文件

共同开发：pilot 400 + confirm 2,000 中移除与 pilot 重叠的126个 base ID所涉及的143图 = 2,257图、2,010个 COCO base ID。保留每个内容下不同来源的真实/生成图，但同一 base ID 的全部图像、JPEG、VAE、seed、后续分支必须整组划分，不能按行随机划分。2,257图不是2,257个独立内容，也不是每个base ID都四类齐全。

`development_ids.csv` 固定图像/标签/来源；`development_branch_hashes.csv` 固定当前源文件与四分支字节；`group_folds.csv` 固定共同5外折以及各外层训练集内4内折；`mlp_early_stop_groups.csv` 固定每个外/内折训练部分的15%内容组早停集，独立于内层验证。ID均为12位字符串，禁止读成整数后直接比较。每个外折402组，约450图。所有detector、模型、q与分支共用这套文件，不复用历史“按行”的划分。当前源图SHA256精确重复为0；近重复/decoded-pixel查重未完成，保留此限制，不能声称全部语义内容已独立。

划分算法：将base ID按SHA256(`E00-v1-20261014|outer|ID`)排序后轮流分给0..4；各外层训练组按SHA256(`E00-v1-20261014|inner|outer|ID`)排序后轮流分给0..3；早停从内层训练按独立哈希排序取ceil(15%)。此为新登记开发折，不声称与旧 sklearn GroupKFold 折相同。所有原图和变换通过ID关联继承，不另抽签。精确重复和近重复关系若后续发现跨base ID，必须在任何训练前合并内容连通组并升协议版本，重新共同登记折，不能只删对某模型不利的图。

## 2. 基线与原始分数契约

`z_T = frozen_detector(T(x))`，正向为Fake；`s_T = sigmoid(z_T)`。raw logit必须来自检测器直接输出的存档，需验证checkpoint、预处理、图像字节与逐图覆盖。禁止以`logit(clip(s))`、逆sigmoid或融合器decision_function冒充检测器原始logit。缺失即登记缺失，即使sigmoid未饱和也不自动认证为原始存档。

| 名称 | 输入/作用 |
|---|---|
| B0_raw | 原图真实raw logit直接排序，不训练、不用测试标签翻方向 |
| B0_LR | `[z_x]`，相同训练/校准协议的单输入LR |
| BJ | `[z_x,z_J80-z_x]` + LR |
| BJR | `[z_x,z_J80-z_x,z_J80R21-z_J80]` + LR |

固定LR：仅训练部分拟合StandardScaler；L2、C=1、solver=liblinear、max_iter=5000、class_weight=balanced、random_state=20261014。每个detector独立拟合。主尺度raw logit，另做相同图/折的sigmoid敏感性对照，名称明确标尺度；不得用已饱和sigmoid替代raw logit。

旧400图C_full系数/阈值仅历史参考，保持存档不覆盖；2,257图重训C6必须另标训练集、尺度、版本。旧四格主表既有结果不重跑。本协议的新FPR目标与分组折不同，旧融合器/旧最大bAcc阈值不能充当新协议冻结模型。

## 3. 选择与嵌套验证

固定参数比较共用5外折；q、特征、超参、模型选择使用外层训练中的4个内容分组内折。内层验证只选候选，外折验证只评价该选择流程。固定C=1 LR另列；调参LR的C=0.1/1/10，RF 300树×max_depth=3/6×min_samples_leaf=10/30，MLP一层16/32×weight_decay=1e-4/1e-2。相同内折/目标/训练样本；不得只调RF/MLP。明确网格成本为LR3、RF4、MLP4个配置，不声称完全相等搜索次数；同时报固定LR和各自完整小网格，不额外给某模型隐藏搜索预算。

RF/MLP登记3个seed：20261014、20261015、20261016，全报且汇总均值/范围，不能选择最好seed。detector/VAE冻结，E03不扩数据、不改输入。RF不使用OOB替代主验证。MLP显式采用`mlp_early_stop_groups.csv`，禁用默认随机行早停；登记Adam、学习率0.001、batch=64、最多500 epochs、早停patience=30，以早停集加权交叉熵选epoch；epoch数只从内层训练的早停划分取得，外折重拟合使用各内折选定epoch的中位数，不能用外折标签定epoch。

为保持各模型训练图一致，MLP在内层确定epoch后，丢弃探测模型，在完整内层训练部分重新拟合Scaler并按固定epoch从头训练，再预测内层验证；该步骤不再早停。外层重拟合同理，固定内层确定的epoch在完整外层训练集从头拟合，外层验证始终不可见。

权重统一：训练折内按类别计数给每类总权重1/2；不另对Fake家族加权，家族宏AUC等权只用于选择/报告。LR/RF使用balanced类权重；MLP用等价的训练折类别加权loss。所有模型同一规则，早停集不得用于拟合Scaler。选择、PCA、分位截断、填补等如将来增加，全部限于内层拟合部分；新加处理必须升协议版本，不能见外折结果追改。

选择主目标为内层逐生成器AUC的等权宏平均；同时列最差组、Real误报和成本。预登记相对BJ/BJR相应对照最差组ΔAUC≥−0.01作为入围稳定性检查，未达到则不自动入围；不看外部池改容忍线。差异不明确时选简单模型，超过BJR仍须比较B0/BJ。q在E02A内层选择，禁止看旧测试选q。不同detector结果独立，不拼接其分数训练同一个融合器。

## 4. 校准与阈值

首选独立内容校准集，只用于冻结模型定阈值，不调q、特征、超参或模型。当前没有核验通过的新独立校准集，不能宣称部署FPR受控。

开发回退：每个外层训练集仅用内折折外Real分数为已选流程定阈值，再评价外层验证；外层验证标签不得参与阈值选择。最终全开发重拟合可登记开发OOF Real定阈值，明确“开发校准”，不得把训练内分数或测试ROC阈值充当校准。跨折/重拟合尺度可能改变，外折OOF不能保证全量模型的测试FPR。

默认目标Real FPR=5%。分数越高越Fake，判定使用`score>threshold`；阈值选Real分数次序统计量中满足经验FP≤floor(alpha*n_real)且尽量低的值（相同分数整体处理），记录规则、样本数、FP数及区间。无Real/非有限值时直接报校准失败，不能临时借测试。只有569个开发Real，1%仅约5图尾部，作为探索诊断且报计数/区间；不得宣称可靠1%控制。独立校准优先至少数千张Real；允许增加预先固定Fake校准样本作诊断，但不得据此重选模型。

## 5. 图像实现契约

主线固定SD2.1 VAE现有权重、float16、每图SHA256(id)前8位整数seed、posterior sample、中心裁至8的倍数、uint8 truncate，保留同一R21 PNG；JPEG q80、subsampling=2(4:2:0)、optimize=False、progressive=False，记录Pillow/libjpeg版本与EXIF/RGB。具体权重/config当前字节哈希见`weight_hashes.csv`，不可只用模型名字判断相同。

实测旧主线有363张Real被裁小，全部Fake的尺寸均为8倍数；旧x/J保留全图，因此几何差异与标签相关。旧BJR是历史路径响应，不能一概称“纯VAE响应”。登记后续默认主分析为`E00-v1-aligned`：这363图使用与现有R21完全相同的中心crop，x_crop、J(x_crop)、R、J(R)同视野；其余1894图沿用原像素。保存identity PNG和crop-only控制（不改像素的图可登记别名及decoded-pixel同一性），原图全图B0_raw另列，B0_LR/BJ/BJR及E01/E02/E03所有候选共同采用aligned视野。补crop/Jcrop不需要重建R。历史全图x/J三路径可作为独立兼容性附表，标`legacy-full-xJ`，不得与aligned候选交叉相减。

精确复用进一步按detector实际输入判断：已读取服务器安装的torchvision CenterCrop源码（`installed_preprocess_source.json`），以其round坐标公式及NPR奇数边裁剪规则证明，363图中DDA有173图、UnivFD/RINE各195图、NPR有35图的原图预处理区域与指定crop-only预处理完全相同；这部分x分数可共用，详见`original_preprocess_equivalence.csv`。证明只适用于按协议无损保存的crop-only原图，不适用于再JPEG的Jcrop；需要padding的改变视野个案未予认证。NPR/UnivFD/RINE新crop/Jcrop分数登记691/531/531条；DDA全图B0与aligned x也只在不等价图额外打分。未来若另有逐字节输入张量同一性证明，可进一步减少前向，不能仅凭文件名/尺寸宣称相同。E00仅登记，不执行补图/预处理张量计算/评分。

E00只登记identity/crop-only缺口，不生成这些文件。矩阵的mode+右下reflect padding/crop-back+round+4:4:4主比较是另一实现，不替换主线R或补齐主线logit。EvalGEN sample+round与旧主线sample+truncate也分别登记。统一PNG不抹去已有JPEG历史。统一尺寸、来源再编码、4:4:4、posterior变化均分开做受控实验。

detector预处理按各自已核验实现固定，详见`implementation_differences.md`；DDA为CenterCrop336+CLIP归一化，NPR为奇数尺寸右/下裁一像素+ImageNet归一化，UnivFD/RINE为CenterCrop224+CLIP归一化。EXIF入口差异不能静默忽略。模型权重与backbone均登记。

## 6. 已看评估、新池与限制

已看COCO locked、EvalGEN（包括Flux近家族）、AIGC固定抽样含ProGAN、旧矩阵smoke、旧pilot/confirm和其错误案例/诊断均回顾性。禁据其成绩选择q、模型、特征、seed、阈值，禁改名“新盲测”。见`evaluation_pool_registry.csv`。

新池仅是待采集/待核验提案：独立内容池N-content；在其基础上另留出从未进入融合开发的生成器家族池N-family；独立于COCO的真实来源池N-real-source；与所有开发/评估内容、prompt和近重复连通组隔离的CAL-independent。家族需按模型谱系核验，不以名字不同就认定独立。若留一生成器，配对内容也必须从训练移除。基础detector训练语料未知，仅可声称融合开发未见。

登记门槛：授权/来源清单、ID、文件SHA256、decoded-pixel重复与近重复/内容/prompt关系、家族谱系、与全部已看清单的交叉查重、Real来源/格式/尺寸、采集与封存时间、访问/评估记录齐全；由不参与开发选型的保管过程冻结并登记后才能称未来确认池。目前没有通过这些门槛的新池，不安排E10。无新池仍可进行冻结开发协议，但任何入围结论仅开发证据。

## 7. 报告规范与停止条件

主报每生成器对相应Real的AUC、等权宏平均、同图ΔAUC、最差组；固定校准阈值实际Real FPR/召回、bAcc、修正与新增错误，保留SD2.1与Real退化。B0直接logit与LR校准对照同时列；对融合同时保留线性值及概率，避免饱和并列混淆。测试ROC的TPR@FPR为描述指标，与冻结阈值结果分栏。

成对bootstrap 2,000次、seed=20261014；COCO按base ID整组，同一轮所有对照共用抽样；其他按prompt/真实内容或近重复连通组；共享Real跨家族共用同轮抽样，不能当多份Real。报告区间但不据CI是否跨零追调。正式池仅候选和阈值冻结后执行一次预登记确认。

记录前向/VAE次数、耗时、显存、失败率。任何失败均登记ID/原因，全部对照使用同一有效集，不能删对候选不利样本；缺失打分不得填0/反推。后续每个E编号独立输出配置、哈希、逐图分数、折、模型、阈值来源和报告。所有实验计算只在compute.example.invalid进行；本地仅审计/协议与文件准备。E00完成后停止，不执行E01/E02/E03或最终评估。

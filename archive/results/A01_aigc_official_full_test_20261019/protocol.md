# A01 冻结执行协议

本轮完整执行依据为同目录 A01_AIGCDETECTBENCHMARK_FULL_TEST_PROMPT_20261019.md。
所有实验计算仅在 compute.example.invalid / researcher；本地仅准备、传输与文件校验。
历史归档只读。本轮不使用 TEST 拟合、选择或校准。

先核验官方当前资源及完整目录，保留所有生成器与合法图；不以历史1600图替代。
稳定 ID = `A01_` + SHA256(UTF8 ZIP 完整相对路径)；碰撞即停止。
VAE seed = int(SHA256(ID).hexdigest()[:8],16)。规则不为复用缓存改变。
EXIF转正/RGB、中心裁到8倍数，三路共享同坐标；JPEG80/420/不优化/不渐进。
SD2.1 VAE 复用已核验权重/config，posterior sample、fp16、uint8 truncate，PNG无后置JPEG。
原图 full B0 保留各鉴伪器原入口；aligned 为共享裁切后的三路。

四鉴伪器均取历史固定分类头前接口，冻结全部原参数、LoRA、聚合器及原头。
S=共享P(d→32)+ReLU，两64→16+ReLU关系，独立32→16→1 MLP。
S_X/S_J/S_V/S_R=(x,x,x)/(x,J,x)/(x,x,R)/(x,J,R)。D_R=共享P后三路96→27→1。
Hx_LR=仅原图 StandardScaler + balanced L2 LR。
S/D均5 outer×3seed；Hx_LR 5 outer；原头AUC只一套，按5历史开发阈值单列二值指标。
S来自DDA R00和其他三detector R01；Hx_LR/D_R来自R02；不使用R03任务模型。

缺失DDA对照只用2257图/2010内容组DEV冻结缓存、共同5外/4内折及显式早停。
D_R正式135拟合(60probe+60inner+15outer)，不追加配置；Hx_LR正式105拟合。
Adam .001、weight_decay .01、batch64、max500、patience30；每fit独立Scaler和初始化。
probe只定epoch后丢弃、inner完整重拟合，outer取四inner中位epoch半整数向上。
LR C=[.01,.1,1,10,100]，内层宏AUC均值，精确并列较小C；选择候选内折模型复用。
阈值为各outer训练侧四inner OOF Real自身分数sort[n-1-floor(.05*n)]，严格score>threshold。
先完成缺失DEV、冻结所有模型/Scaler/阈值与远端重载，之后才计算TEST性能。

预登记重载：同形状DEV张量与保存二进制预测逐位相等；文本CSV atol=1e-12,rtol=0。
基础head replay精确一致；维数/finite/严格权重加载smoke不查看性能。

完整规模确定后、性能前冻结N及预算：无复用时VAE≤N、JPEG≤N，四模型三分支≤12N，全图≤4N。
按字节同一性减少前向，分片留存h与logit，失败完整保留并统一有效交集。
不能完整覆盖则明确有效子集/缺失，不能宣称全量完成。

外部bootstrap固定2000次、seed20261019；按冻结外部内容组件排序，等概率有放回抽组件。
每轮所有模型、seed、折、detector共用组件权重，跨生成器共享Real共权。
各模型先各算指标，先同seed的5outer均值，再3seed均值；无分数集成，无重复样本扩增。
逐生成器与等权全部宏、最差组、排除ProGAN宏；原生pre-sigmoid AUC/AP。
报告Real/Fake数、组件数、FP/FPR、TP/召回、ACC/bAcc及区间，错误修正/新增ID。
主配对 S_R−B0_aligned/Hx_LR/S_X/S_J/D_R，补充S_R−S_V、S_J−S_X、S_V−S_X、S_R−B0_full AUC。
两类缺席bootstrap登记无效，不重抽。区间不含训练/校准/选择不确定性，未校正多重比较。

交付所有协议、代码、模型/Scaler、预测/阈值、统计、日志/清单/哈希、REPORT.md、PPT_SUMMARY.md。
大图像/h可留远端，提供路径/哈希/索引及重建说明。同步逐文件核验后停止，不启动其他实验。

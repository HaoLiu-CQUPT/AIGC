# R04：框架修改的全因子消融

用户授权日期：2026-10-23。全部训练、特征读取、统计在服务器执行；历史目录只读。

固定四个冻结鉴伪器 DDA 作者权重、NPR、UnivFD、RINE-4class，复用已验证的 x / JPEG80 / 纯 SD2.1 VAE 特征，不重新生成图片，不微调基础鉴伪器。

## 预登记的十二种架构

命名 `pre|post` × `x|no_x` × `concat|abs|signed`。

- pre：保持旧顺序，P(d→32)+ReLU 共享；E_J/E_R(64→16)+ReLU。去掉 x 时 E 输入32维。
- post：先 E_J([h_x,h_J])、E_R([h_x,h_R])，各 Linear(2d,32)+ReLU；再共享 P(32,16)+ReLU。去掉 x 时 E_J(h_J)、E_R(h_R)，各 Linear(d,32)+ReLU。最终每路仍16维。
- concat：拼接两路16维，模块B为32→16→1。
- abs：逐元素绝对差 abs(r_J-r_R)，保留16维，模块B为16→16→1；不取标量平均。
- signed：逐元素有符号差 r_J-r_R，保留16维，模块B为16→16→1。
- 所有线性层偏置开启，P/E和模块B隐层后ReLU，输出为fake logit。
- no_x 的 Scaler 只拟合实际使用的 J/R 分支；输入中完全不含 h_x。图像 x 仅用于生成两种变换。

pre_x_concat 是精确旧框架重跑；对旧模型保存预测做数值复现核对。主单项对比为 post_x_concat、pre_no_x_concat、pre_x_abs、pre_x_signed 分别减 pre_x_concat；全部组合也报告，不根据结果删组。

顺序改变后线性层输入维度与参数量也改变，报告每组参数量，不把改善单独归因为操作顺序；差分组模块B输入缩短也报告容量差异。

## 训练与评估

固定E00-v1-aligned 2,257图、2,010内容base ID、5外折/4内折、显式内容组早停；seed 20261014/15/16。共享Scaler每次仅训练侧拟合；所有模块每次从头训练；Adam lr=.001, weight_decay=.01, batch64, max500epoch, patience30, 类别平衡BCE。每个内折probe只通过早停组BCE定epoch，丢弃后完整内折训练重拟合；外折epoch为四内折选定epoch的中位数四舍五入。外折不选超参、阈值或epoch。

每个外折用其训练侧4内折OOF分数确定两个阈值：主操作点为训练侧Real目标FPR≤5%的保守顺序统计量，严格 score>threshold 判假；辅助操作点为固定logit0（sigmoid .5）。不得在外折或外部测试调阈值。5%是校准目标，不保证外部FPR。

报告AUC、ACC、BACC、真图检出率TNR、假图检出率TPR、FPR、precision、F1、TN/FP/FN/TP，逐生成器、宏平均、最差组、各seed、各折及合并OOF。开发AUC主值用各折AUC加权平均，另列合并OOF AUC（不同折logit尺度可能不同）。ACC在真假数量不均衡时会偏重多数类。

配对bootstrap以base ID为单位，2,000次、固定seed20261023，全部方法共用抽样；主结论依据BACC/TNR/TPR与AUC共同判断，不只比较AUC。区间是开发证据，多个探索对比不称确认性发现。

如A01外部特征完整可读，全部12组使用冻结开发外折模型与对应阈值复评同一共同有效子集（不选最优组后才测），逐生成器报告并与旧框架及原鉴伪器对照。A01基准已见，且历史处理失败样本仍排除；不称新盲测或完整无缺失评估。外部统计按各模型指标先算再等权平均seed与fold，禁止以测试标签挑模型或调阈值。

代码/协议/配置和依赖在正式训练前哈希锁定；模型与Scaler保存，可重载预测；不覆盖历史结果。后续若修复实现错误，记录修复与影响并重新核验。

from common import *
m=load(ROOT/'shared_cache_manifest.json')
text=f'''# E01共享raw-logit缓存使用说明

远端目录：{ROOT}
本地同步目录：D:\\AIGC\\results\\E01_dda_author_no_generation_jpeg_20261014

缓存：shared_raw_logits.csv
SHA256：{m['sha256']}
协议：{m['protocol']}；作者DDA checkpoint：{m['checkpoint_sha256']}
预处理哈希：{m['preprocess_sha256']}
共同折哈希：{m['group_folds_sha256']}

覆盖2,257个图像ID、2,010个base ID，x/J80/R21/J80R21各2,257行，共9,028行。id、base_id均必须按字符串读入，保留base_id的12位前导零。唯一键是(id,branch)，不要按行序合并。logit是直接detector输出，sigmoid是对应torch.sigmoid；融合score另见outer_predictions.csv。

E03固定BJR：x=logit[x]，J=logit[J80]，JR=logit[J80R21]；输入[x,J-x,JR-J]。无需前向；不能自动用GR/G4替换。StandardScaler、融合训练和校准仍需按原共同折独立执行。

E02A复用x、R21、q80的J80与J80R21。其他q两侧raw logit仍缺，需另获执行授权并核验额外q图像；预算18,056次前向。现有R21图像必须复用，不重新VAE。

共享四分支全部为aligned。363张Real的x/J80引用本次controls/crop与J80crop；其余1,894图沿用旧像素。R21/J80R21仍为现有归档路径。图像路径为服务器绝对路径，文件/像素/张量哈希及reuse_source均在缓存中；本地CSV足以进行融合统计，图像控制保留在服务器controls/。原图全图B0另在full_image_B0_logits.csv，不与aligned配对响应交叉相减。

tensor_reuse_proof.csv保存直接张量字节比对，additional_tensor_equivalences.csv保存E00坐标证明之外的两张Real证据。config.json、preprocess.json、verified_input_artifacts.csv和artifact_sha256.csv可核验完整实现与依赖。无新盲测或独立校准，当前仅开发证据。
'''
(ROOT/'SHARED_CACHE.md').write_text(text,encoding='utf-8')
print('SHARED_CACHE_README_COMPLETE')

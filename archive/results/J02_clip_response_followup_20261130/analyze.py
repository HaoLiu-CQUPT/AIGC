"""Compare the frozen R08 heads on the original J02 A01 sample."""

import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT.parent
J01 = RESULTS / 'J01_jpeg_quality_trajectory_20261026'
J02 = RESULTS / 'J02_score_conditioned_jpeg_20261027'
R08 = RESULTS / 'R08_clip_detectors_comparison_20261104'
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
DETECTORS = {'fatformer': 'FatFormer', 'c2pclip': 'C2P-CLIP'}


def json_file(path):
    return json.loads(path.read_text())


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(name, rows):
    with (OUT / name).open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_scores(detector, scope, manifest_hash, environment, qualities):
    cache = R08 / f'{scope}_features' / detector
    contract = json_file(cache / 'contract.json')
    done = json_file(cache / 'completion.json')
    assert sha(cache / 'contract.json') == done['contract_sha256']
    assert sha(cache / 'logits.npy') == done['logits_sha256']
    assert contract['manifest_sha256'] == manifest_hash
    assert contract['frozen'] and contract['complete_official_forward']
    assert contract['original_head_retained'] and done['model_unchanged']
    assert all(contract[k] == environment[k] for k in ('Pillow', 'libjpeg'))
    assert contract['jpeg'] == dict(subsampling=2, optimize=False, progressive=False,
                                   independent_from_same_aligned_x=True)
    slots = [0] + [1 + contract['qualities'].index(q) for q in qualities[1:]]
    logits = np.load(cache / 'logits.npy')
    valid = np.load(cache / 'valid.npy')
    assert len(logits) == len(valid) == done['N'] and int(valid.sum()) == done['valid']
    assert np.array_equal(valid, np.isfinite(logits).all(axis=1))
    return logits[:, slots].astype(float), valid


def content_components(real, fake, content):
    parent = {c: c for c in content}

    def find(group):
        while parent[group] != group:
            parent[group] = parent[parent[group]]
            group = parent[group]
        return group

    for r, f in zip(real, fake):
        a, b = find(content[r]), find(content[f])
        parent[max(a, b)] = min(a, b)
    return np.unique([find(content[i]) for i in real], return_inverse=True)[1]


def order(gap):
    return (gap > 0).astype(float) + 0.5 * (gap == 0)


def bootstrap(values, components, config):
    n = len(set(components))
    sums = np.zeros((n, values.shape[1]))
    np.add.at(sums, components, values)
    sizes = np.bincount(components)
    rng = np.random.default_rng(config['seed'])
    weights = rng.multinomial(n, np.full(n, 1 / n), size=config['bootstrap'])
    return np.quantile((weights @ sums) / (weights @ sizes)[:, None], [0.025, 0.975], axis=0)


def draw(curves, comparisons, qualities):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    font = Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    if font.exists():
        font_manager.fontManager.addfont(font)
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=font).get_name()
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False,
                         'font.size': 11, 'axes.unicode_minus': False})
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.9), sharex='col', layout='constrained')
    fig.suptitle('追加 JPEG 压缩后，FatFormer 和 C2P-CLIP 的判假分数怎么变？', fontsize=16)
    x = np.arange(len(qualities))
    for column, name in enumerate(DETECTORS.values()):
        upper, lower = axes[:, column]
        for label, color, legend in [(0, '#2864A4', '真图'), (1, '#CC613C', '假图')]:
            rows = [r for r in curves if r['detector'] == name and r['label'] == label and r['generator'] == 'ALL']
            upper.plot(x, [r['median'] for r in rows], 'o-', color=color, label=legend)
            upper.fill_between(x, [r['p25'] for r in rows], [r['p75'] for r in rows], color=color, alpha=.15)
        upper.axhline(0, color='#808080', ls=':', lw=1)
        upper.set(title=f'{name}  |  全体 6,800 张', ylabel='相对原图的分数变化 Δz')
        upper.legend(frameon=False, ncol=2)

        rows = [r for r in comparisons if r['detector'] == name and r['generator'] == 'ALL'
                and r['caliper_sigma'] == .1 and r['q'] != 0]
        for key, color, legend in [('raw', '#247D9A', '原始响应'), ('residual', '#775998', '扣除仿射预测后')]:
            lower.plot(x[1:], [100*r[key] for r in rows], 'o-', color=color, label=legend)
            lower.fill_between(x[1:], [100*r[key+'_low'] for r in rows],
                               [100*r[key+'_high'] for r in rows], color=color, alpha=.12)
        lower.axhline(50, color='#808080', ls=':', lw=1)
        lower.set(title=f'{name}  |  原图分数接近的 {rows[0]["pairs"]:,} 对', ylim=(0, 100),
                  ylabel='真图响应 > 假图响应的比例 (%)', xlabel='JPEG 质量',
                  xticks=x, xticklabels=['原图'] + [str(q) for q in qualities[1:]])
        lower.legend(frameon=False, loc='lower right')
        for axis in (upper, lower):
            axis.grid(axis='y', alpha=.18)
    fig.supxlabel('上排阴影为四分位范围。下排阴影为 95% 内容组件 bootstrap 区间。', fontsize=10)
    fig.savefig(OUT / 'jpeg_response.png', dpi=160)
    plt.close(fig)


def main():
    sys.path.insert(0, str(J02 / 'scripts'))
    from j02_analyze import match

    config = json_file(J02 / 'config.json')
    qualities = config['qualities']
    environment = json_file(J01 / 'environment.json')
    lock = json_file(R08 / 'sample_lock.json')
    j01_manifest = J01 / 'sample_manifest.jsonl'
    assert sha(j01_manifest) == json_file(J01 / 'sample_lock.json')['sha256']
    sample = [r for r in jsonl(j01_manifest) if r['split'] == 'external']
    manifests = {}
    for scope in ('external', 'development'):
        source = R08 / f'{scope}_manifest.jsonl'
        assert sha(source) == lock[f'{scope}_manifest_sha256']
        manifests[scope] = jsonl(source)
    by_id = {r['id']: i for i, r in enumerate(manifests['external'])}
    indices = [by_id[r['id']] for r in sample]
    assert len(set(indices)) == 6800
    for r, i in zip(sample, indices):
        original = manifests['external'][i]
        assert all(r[k] == original[k] for k in ('id', 'label', 'generator', 'component_id'))
        assert r['analysis_pixel_sha256'] == original['aligned_pixel_sha256']
        assert r['original_source_sha256'] == original['file_sha256']
    y, gen, content = (np.array([r[k] for r in sample]) for k in ('label', 'generator', 'component_id'))
    groups = sorted(set(gen))
    val = np.array([r['role'] == 'validation' for r in manifests['development']])
    assert len(groups) == 17 and np.bincount(y).tolist() == [3400, 3400] and val.sum() == 5000

    curves, comparisons, coverage, pair_rows, fits = [], [], [], [], []
    for det, name in DETECTORS.items():
        external, valid = load_scores(det, 'external', lock['external_manifest_sha256'], environment, qualities)
        dev, dev_valid = load_scores(det, 'development', lock['development_manifest_sha256'], environment, qualities)
        assert valid[indices].all() and dev_valid[val].all()
        z = external[indices]
        x_dev = dev[val, 0]
        sigma = float(x_dev.std())
        # Estimate only the nuisance relationship from fixed development data, without labels.
        affine = np.linalg.lstsq(np.column_stack([x_dev, np.ones(len(x_dev))]), dev[val], rcond=None)[0]
        delta = z - z[:, :1]
        residual = z - (z[:, :1] * affine[0] + affine[1])
        for j, q in enumerate(qualities):
            fits.append(dict(detector=name, q=q, N=len(x_dev), original_std=sigma,
                             slope=affine[0, j], intercept=affine[1, j]))
            for group in ['ALL', 'MACRO', *groups]:
                for label in (0, 1):
                    mask = y == label
                    if group == 'MACRO':
                        v = np.mean([np.quantile(delta[mask & (gen == g), j], [.25, .5, .75])
                                     for g in groups], axis=0)
                    else:
                        if group != 'ALL':
                            mask &= gen == group
                        v = np.quantile(delta[mask, j], [.25, .5, .75])
                    curves.append(dict(detector=name, generator=group, q=q, label=label,
                                       N=int(mask.sum()), p25=v[0], median=v[1], p75=v[2]))
        for band in (.1, .05, .2):
            pairs, counts = match(y, z[:, 0], gen, band * sigma)
            coverage.extend(dict(detector=name, caliper_sigma=band, **r) for r in counts)
            pg = np.array([g for g, _, _, _ in pairs])
            real = np.array([r for _, r, _, _ in pairs])
            fake = np.array([f for _, _, f, _ in pairs])
            distance = np.array([d for _, _, _, d in pairs])/sigma
            assert len(set(real)) == len(set(fake)) == len(pairs) and np.max(distance) <= band
            if band == .1:
                pair_rows.extend(dict(detector=name, generator=g, real_id=sample[r]['id'], fake_id=sample[f]['id'],
                                      real_z0=z[r, 0], fake_z0=z[f, 0], distance_sigma=d)
                                 for g, r, f, d in zip(pg, real, fake, distance))
            raw_gap = delta[real] - delta[fake]
            residual_gap = residual[real] - residual[fake]
            raw = order(raw_gap)
            res = order(residual_gap)
            base = order(z[fake, 0] - z[real, 0])
            components = content_components(real, fake, content)
            lo, hi = bootstrap(np.column_stack([raw, res]), components, config)
            for group in ['ALL', 'MACRO', *groups]:
                selected = [pg == g for g in groups if (pg == g).sum() >= config['matched_min_pairs']] if group == 'MACRO' else [np.ones(len(pg), bool) if group == 'ALL' else pg == group]
                if not selected or min(s.sum() for s in selected) < config['matched_min_pairs']:
                    continue
                mask = np.logical_or.reduce(selected)
                for j, q in enumerate(qualities):
                    comparisons.append(dict(detector=name, generator=group, caliper_sigma=band, q=q,
                        pairs=int(mask.sum()), represented_groups=len(set(pg[mask])),
                        components=len(set(components[mask])), mean_distance_sigma=float(distance[mask].mean()),
                        raw=np.mean([raw[s, j].mean() for s in selected]), raw_low=lo[j] if group == 'ALL' else '',
                        raw_high=hi[j] if group == 'ALL' else '', residual=np.mean([res[s, j].mean() for s in selected]),
                        residual_low=lo[len(qualities)+j] if group == 'ALL' else '',
                        residual_high=hi[len(qualities)+j] if group == 'ALL' else '',
                        real_median=np.mean([np.median(delta[real[s], j]) for s in selected]),
                        fake_median=np.mean([np.median(delta[fake[s], j]) for s in selected]),
                        median_raw_pair_gap=np.mean([np.median(raw_gap[s, j]) for s in selected]),
                        original_fake_higher=np.mean([base[s].mean() for s in selected])))

    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in [('trajectory.csv', curves), ('matched_response.csv', comparisons), ('matched_coverage.csv', coverage),
                       ('matched_pairs.csv', pair_rows), ('development_affine.csv', fits)]:
        write_csv(name, rows)
    draw(curves, comparisons, qualities)
    files = ['trajectory.csv', 'matched_response.csv', 'matched_coverage.csv', 'matched_pairs.csv', 'development_affine.csv', 'jpeg_response.png']
    receipt = dict(status='COMPLETE', cache_only=True, new_forwards=0, external=len(sample), excluded=0,
                   exact_source_and_aligned_pixel_hash_matches=len(sample), r08_development_validation=int(val.sum()),
                   historical_J02_fit_used=False, generator_count=len(groups), seed=config['seed'],
                   bootstrap=config['bootstrap'], script_sha256=sha(Path(__file__)),
                   r08_manifests=lock, j01_sample_manifest_sha256=sha(j01_manifest),
                   files={name: sha(OUT / name) for name in files})
    (OUT / 'completion.json').write_text(json.dumps(receipt, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()

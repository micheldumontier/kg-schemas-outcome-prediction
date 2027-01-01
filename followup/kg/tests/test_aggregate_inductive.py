import json
import numpy as np
import pytest
from scipy import stats
import aggregate_inductive as ai
from corrected_stats import corrected


def write(root, run, auc, config=None, folds=range(10)):
    d = root / run
    d.mkdir(parents=True)
    for k in folds:
        r = dict(run=run, fold=k, auc_weighted=float(auc[k]))
        if config:
            r['config'] = config
        (d / f'fold{k}.json').write_text(json.dumps(r))


def test_compare_matches_corrected_stats_and_hand_formula():
    rng = np.random.default_rng(3)
    a, b = rng.uniform(.7, .9, 10), rng.uniform(.7, .9, 10)
    r, ref = ai.compare(a, b), corrected(a - b)
    assert r['diff'] == pytest.approx(ref['diff'])
    assert r['p_corr'] == pytest.approx(ref['p_corr'])
    assert r['ci'] == pytest.approx(ref['ci'])
    naive = stats.ttest_rel(a, b)
    assert r['p_corr'] == pytest.approx(2 * stats.t.sf(abs(naive.statistic) / np.sqrt(2.25), 9))


def test_read_rejects_incomplete_or_mismatched_runs(tmp_path):
    cfg = dict(seed=0, layers=3, epochs=2000, protocol='inductive-v1')
    auc = np.full(10, .8)
    write(tmp_path, 'nine', auc, cfg, range(9))
    write(tmp_path, 'smoke', auc, dict(cfg, epochs=2))
    write(tmp_path, 'nan', np.r_[auc[:9], np.nan], cfg)
    for run in ('nine', 'smoke', 'nan'):
        with pytest.raises(ValueError):
            ai.read(tmp_path, run, cfg)


def test_main_reports_signed_differences(tmp_path, monkeypatch):
    base = np.linspace(.75, .84, 10)
    noise = np.tile([.001, -.001], 5)
    write(tmp_path / 'o', 'MIMIC24_GBM', base + .02)
    for i, (v, layers) in enumerate([('sphn_ts', 3), ('caresm_ts', 4), ('caresm_comp', 3)]):
        write(tmp_path / 'o', f'MIMIC24_{v}', base)
        write(tmp_path / 'i', f'MIMIC24s0_{v}_inductive_e2000', base - .01 * (i + 1) + noise,
              dict(seed=0, layers=layers, epochs=2000, protocol='inductive-v1'))
    write(tmp_path / 'f', 'MIMIC24_sphn_ts_foldstd', base + .01)
    out = tmp_path / 's.json'
    monkeypatch.setattr('sys.argv', ['x', str(tmp_path / 'i'), str(tmp_path / 'o'), str(out),
                                     '--foldwise', str(tmp_path / 'f')])
    ai.main()
    s = json.loads(out.read_text())
    sphn = s['variants'][0]
    assert sphn['vs_original']['diff'] == pytest.approx(-.01)
    assert sphn['vs_gbm']['diff'] == pytest.approx(-.03)
    assert sphn['vs_foldwise_transductive']['diff'] == pytest.approx(-.02)
    assert 'vs_foldwise_transductive' not in s['variants'][2]
    assert s['schema_contrasts'][0]['inductive']['diff'] == pytest.approx(-.01)

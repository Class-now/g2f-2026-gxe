"""Smoke test: synthetic data (60 hybrids, 3 fields x 5 years + 3 test fields) through thin, cv, predict,
check, select, report and the S5 dry-run of run.py, and the guard that stops a work folder from being reused with
other data. Runs in about a minute."""
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RUN = Path(__file__).resolve().parents[1] / 'run.py'
WX = ['T2M_MAX', 'T2M_MIN', 'PRECTOTCORR', 'ALLSKY_SFC_SW_DWN', 'RH2M', 'GWETROOT']


def make_data(root, seed=1):
    rng = np.random.default_rng(seed)
    tr, te = root / 'Training_Data', root / 'Testing_Data'
    tr.mkdir(parents=True)
    te.mkdir(parents=True)
    hyb = [f'A{i}/B{j}' for i in range(10) for j in range(6)]
    nsite = 400
    geno = rng.integers(0, 3, size=(len(hyb), nsite))
    beta = rng.normal(0, 0.15, nsite)
    g = geno @ beta
    locs = {'IAH1': (42.0, -93.6), 'NEH1': (41.2, -96.5), 'TXH2': (30.5, -96.4)}
    rows, meta, ec, wx = [], [], [], []
    for y in range(2021, 2027):
        for k, (loc, (la, lo)) in enumerate(locs.items()):
            env = f'{loc}_{y}'
            meta.append({'Year': y, 'Env': env, 'Weather_Station_Latitude (in decimal numbers NOT DMS)': la,
                         'Weather_Station_Longitude (in decimal numbers NOT DMS)': lo,
                         'Latitude_of_Field_Corner_#1 (lower left)': la,
                         'Longitude_of_Field_Corner_#1 (lower left)': lo})
            ec.append(dict({'Env': env}, **{f'ec{i}': rng.normal() + k for i in range(5)}))
            for m in range(5, 10):
                for d in (1, 15):
                    wx.append(dict({'Env': env, 'Date': int(f'{y}{m:02d}{d:02d}')},
                                   **{c: rng.normal(20 + k, 3) for c in WX}))
            start = (y - 2021) * 8
            idx = [(start + i) % len(hyb) for i in range(30)]
            for i in idx:
                rows.append({'Env': env, 'Year': y, 'Hybrid': hyb[i],
                             'Yield_Mg_ha': 10 + 2 * k + g[i] * (1 + 0.3 * k) + rng.normal(0, 1)})
    df = pd.DataFrame(rows)
    df[df['Year'] < 2026].to_csv(tr / '1_Training_Trait_Data_2014_2025.csv', index=False)
    t = df[df['Year'] == 2026][['Env', 'Hybrid']].copy()
    t = pd.concat([t, pd.DataFrame({'Env': ['IAH1_2026'], 'Hybrid': ['X1/Y1']})], ignore_index=True)
    t['Yield_Mg_ha'] = np.nan
    t.to_csv(te / '1_Submission_Template_2026.csv', index=False)
    M = pd.DataFrame(meta)
    M[M['Year'] < 2026].to_csv(tr / '2_Training_Meta_Data_2014_2025.csv', index=False)
    M[M['Year'] == 2026].to_csv(te / '2_Testing_Meta_Data_2026.csv', index=False)
    E = pd.DataFrame(ec)
    E[~E['Env'].str.endswith('2026')].to_csv(tr / '6_Training_EC_Data_2014_2025.csv', index=False)
    E[E['Env'].str.endswith('2026')].to_csv(te / '6_Testing_EC_Data_2026.csv', index=False)
    W = pd.DataFrame(wx)
    W[~W['Env'].str.endswith('2026')].to_csv(tr / '4_Training_Weather_Data_2014_2025_full_year.csv', index=False)
    W[W['Env'].str.endswith('2026')].to_csv(te / '4_Testing_Weather_Data_2026_full_year.csv', index=False)
    gt = {0: '0/0', 1: '0/1', 2: '1/1'}
    with gzip.open(tr / '5_Genotype_Data_All_2014_2027_hybrids_400kSites.vcf.gz', 'wt') as f:
        f.write('##fileformat=VCFv4.2\n')
        f.write('\t'.join(['#CHROM', 'POS', 'ID', 'REF', 'ALT', 'QUAL', 'FILTER', 'INFO', 'FORMAT'] + hyb) + '\n')
        for s in range(nsite):
            f.write('\t'.join(['1', str(s + 1), f's{s}', 'A', 'G', '.', 'PASS', '.', 'GT'] +
                              [gt[v] for v in geno[:, s]]) + '\n')


def run(*args, cwd=None, fail=False):
    """Run a subcommand in-process (imports once, so the test stays fast). fail=True expects an error exit and
    returns its message."""
    import importlib.util
    import contextlib
    import io
    spec = importlib.util.spec_from_file_location('g2f_run', RUN)
    mod = sys.modules.get('g2f_run')
    if mod is None:
        mod = importlib.util.module_from_spec(spec)
        sys.modules['g2f_run'] = mod
        spec.loader.exec_module(mod)
    buf = io.StringIO()
    argv = sys.argv
    sys.argv = ['run.py', *args]
    code = 0
    try:
        with contextlib.redirect_stdout(buf):
            mod.main()
    except SystemExit as e:
        code = e.code or 0
    finally:
        sys.argv = argv
    if fail:
        assert code not in (0, None), buf.getvalue()[-3000:]
        return str(code)
    assert code == 0, buf.getvalue()[-3000:]
    return buf.getvalue()


def test_smoke(tmp_path):
    data = tmp_path / 'data'
    make_data(data)
    common = ['--data', str(data), '--work', str(tmp_path / 'work'), '--out', str(tmp_path / 'out'), '--fast']
    (tmp_path / 'out').mkdir()
    run('thin', *common, '--step', '1', cwd=tmp_path)
    info = json.loads((tmp_path / 'work' / 'geno_thin.json').read_text())
    assert info['hybrids'] == 60 and info['markers'] > 100
    assert json.loads((tmp_path / 'work' / 'data.json').read_text())['data'] == 'data'
    run('cv', *common, '--lines', 'main_v5,main_arc,main,dom,lgb,fa,site,ens', '--schemes', 'newcross,dropyear',
        '--seedsets', '0,1', cwd=tmp_path)
    run('select', *common, cwd=tmp_path)
    assert 'D1: main_arc -> main' in (tmp_path / 'out' / 'select.md').read_text()
    run('predict', *common, '--lines', 'main_v5,main_arc,main,lgb,fa,dom,ens', cwd=tmp_path)
    m = pd.read_csv(tmp_path / 'out' / 'submission_main.csv')['Yield_Mg_ha']
    ma = pd.read_csv(tmp_path / 'out' / 'submission_main_arc.csv')['Yield_Mg_ha']
    assert not np.allclose(m, ma)  # main uses the dominance-kernel blend (config main_base = dom)
    out = run('check', *common, *[str(tmp_path / 'out' / f'submission_{l}.csv') for l in ('main', 'lgb', 'ens')],
              cwd=tmp_path)
    res = [json.loads(l) for l in out.splitlines() if l.startswith('{')]
    assert len(res) == 3 and all(r['ok'] for r in res)
    assert res[0]['rows_without_genotype'] == 1
    run('report', *common, '--pairs', 'main_v5/0:main/0,main_arc/0:main/0', cwd=tmp_path)
    table = (tmp_path / 'out' / 'cv_table.md').read_text()
    assert '| main_v5 | s0 | a |' in table and '| main_arc | s0 | a |' in table
    assert (tmp_path / 'out' / 'line_corr.md').exists()
    run('blend', *common, cwd=tmp_path)
    dry = (tmp_path / 'out' / 's5_dryrun.md').read_text()
    assert 'Rule chosen' in dry and '## (b) newcross, all hybrids' in dry and '## (a) newcross, both parents seen' in dry
    # S5 weights from leaderboard scores under each rule of config.json (s5_rule)
    base = json.loads((RUN.parent / 'config.json').read_text())
    got = {}
    for rule in ('equal', 'half', 'wstar'):
        cfg = tmp_path / f'config_{rule}.json'
        cfg.write_text(json.dumps(dict(base, s5_rule=rule)))
        out = run('blend', *common, '--config', str(cfg), '--scores', '0.30,0.20,0.25,0.28', cwd=tmp_path)
        got[rule] = [json.loads(l) for l in out.splitlines() if l.startswith('{')][-1]
    w = np.array(got['wstar']['w_star'])
    assert abs(w.sum() - 1) < 1e-9 and (w >= 0).all()
    assert np.allclose(got['wstar']['weights'], w)
    assert np.allclose(got['half']['weights'], 0.5 * w + 0.125)
    assert np.allclose(got['equal']['weights'], 0.25)
    cfg.write_text(json.dumps(dict(base, s5_rule='other')))
    assert 's5_rule' in run('blend', *common, '--config', str(cfg), '--scores', '0.30,0.20,0.25,0.28', fail=True)


def test_work_bound_to_data(tmp_path):
    """The same work folder with other data stops; --refit --force clears the cache and re-binds it."""
    d1, d2 = tmp_path / 'd1', tmp_path / 'd2'
    make_data(d1)
    make_data(d2, seed=2)
    work, out = tmp_path / 'work', tmp_path / 'out'
    out.mkdir()
    c1 = ['--data', str(d1), '--work', str(work), '--out', str(out), '--fast']
    c2 = ['--data', str(d2), '--work', str(work), '--out', str(out), '--fast']
    run('thin', *c1, '--step', '1')
    run('predict', *c1, '--lines', 'main_arc')
    msg = run('predict', *c2, '--lines', 'main_arc', fail=True)
    assert 'was built from data "d1"' in msg and '1_Training_Trait_Data' in msg
    run('thin', *c2, '--step', '1', '--force', fail=True)          # --force alone is not enough
    run('thin', *c2, '--step', '1', '--refit', '--force')
    assert not (work / 'parts').exists()                         # cached parts of d1 are gone
    assert json.loads((work / 'data.json').read_text())['data'] == 'd2'
    run('predict', *c2, '--lines', 'main_arc')
    run('predict', *c1, '--lines', 'main_arc', fail=True)

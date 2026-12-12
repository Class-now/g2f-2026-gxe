#!/usr/bin/env python
"""G2F 2026 GxE maize yield prediction: one entry point for data, validation, prediction and checks.

Subcommands (run `python run.py <cmd> --help`):
  fetch    download the organisers' data folder (Google Drive) and write a file manifest
  thin     thin the 400k-site hybrid VCF to a dosage matrix (every 15th site, MAF >= 0.05)
  cv       year-held-out validation for one or more model lines; caches per-fold predictions
  predict  fit on all training years and predict the 2026 template for one or more lines
  blend    build the `ens` line, the S5 weight dry-run, and S5 weights from leaderboard scores
  check    validate a submission CSV against the template
  report   write the validation tables (cv_table.md, cv_rework.json, line_corr.md)
  compare  paired bootstrap over fields between two validated lines
  diag     diagnostics for 2025 and for predictions stuck at the lower clip
  seen     weight of the observed mean for hybrids already tested (B5)
  select   choose the fa / site settings and apply the D1 rule to main (site part, then the kernel of the blend)
  stamp    bind a work folder built before work/data.json existed to its data
  all      thin -> predict every line -> blend -> check (what a fresh clone runs)

All paths are arguments (--data, --work, --out). Nothing is read from fixed locations.
A work folder belongs to one data set (work/data.json, sha256 of every input file): running with other data stops
with an error. Use a new --work folder for new data (or --refit --force to clear and re-bind the old one).
"""
import os
import sys

_THREADS = '4'
for _i, _a in enumerate(sys.argv):
    if _a == '--threads' and _i + 1 < len(sys.argv):
        _THREADS = sys.argv[_i + 1]
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_v] = _THREADS

import argparse
import gzip
import hashlib
import json
import pickle
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.linalg import eigh, solve

HERE = Path(__file__).resolve().parent
DRIVE_FOLDER = 'https://drive.google.com/drive/folders/1qXR0UV-iQA5vz3ICwtIhrq2XmHL84jru'
TRAIT = 'Training_Data/1_Training_Trait_Data_2014_2025.csv'
TR_META = 'Training_Data/2_Training_Meta_Data_2014_2025.csv'
TR_WX = 'Training_Data/4_Training_Weather_Data_2014_2025_full_year.csv'
TR_EC = 'Training_Data/6_Training_EC_Data_2014_2025.csv'
VCF = 'Training_Data/5_Genotype_Data_All_2014_2027_hybrids_400kSites.vcf.gz'
TE_TMPL = 'Testing_Data/1_Submission_Template_2026.csv'
TE_META = 'Testing_Data/2_Testing_Meta_Data_2026.csv'
TE_WX = 'Testing_Data/4_Testing_Weather_Data_2026_full_year.csv'
TE_EC = 'Testing_Data/6_Testing_EC_Data_2026.csv'
WX_COLS = ['T2M_MAX', 'T2M_MIN', 'PRECTOTCORR', 'ALLSKY_SFC_SW_DWN', 'RH2M', 'GWETROOT']

SCHEMES = {
    # (a)/(b): drop every row of the held-out year's hybrids from all years ("new crosses")
    'newcross': [2022, 2023, 2024, 2025],
    # (c): drop the held-out year only; its hybrids may appear in other years
    'dropyear': [2023, 2024, 2025],
    # (d): train on earlier years only
    'prevyears': [2023, 2024, 2025],
}
LINES = ['main_v5', 'main_arc', 'main', 'lgb', 'fa', 'dom', 'site', 'ens']
LGB_PARAMS = dict(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=40,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.7)


# ----------------------------------------------------------------------------- utilities

def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def zs(x):
    x = np.asarray(x, dtype=float)
    return (x - np.nanmean(x)) / (np.nanstd(x) + 1e-9)


def zs_by(x, groups):
    s = pd.Series(np.asarray(x, dtype=float))
    g = s.groupby(np.asarray(groups))
    return ((s - g.transform('mean')) / (g.transform('std', ddof=0) + 1e-9)).values


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def code_commit():
    try:
        c = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=HERE, capture_output=True, text=True).stdout.strip()
        d = subprocess.run(['git', 'status', '--porcelain', '--', '.'], cwd=HERE, capture_output=True,
                           text=True).stdout.strip()
        return c + ('-dirty' if d else '')
    except Exception:
        return 'unknown'


def par(h):
    p = h.split('/')
    return (p[0], p[1]) if len(p) == 2 else (h, '?')


def load_cfg(path=None):
    return json.loads(Path(path or HERE / 'config.json').read_text(encoding='utf-8'))


def lgb_model(seed, fast=False, threads=4):
    import lightgbm as lgb
    p = dict(LGB_PARAMS)
    if fast:
        p['n_estimators'] = 30
        threads = 1
    return lgb.LGBMRegressor(**p, verbose=-1, random_state=seed, n_jobs=threads, deterministic=True,
                             force_row_wise=True)


# ----------------------------------------------------------------------------- fetch / thin

def manifest(data):
    data = Path(data)
    files = []
    for p in sorted(data.rglob('*')):
        if not p.is_file() or p.name.endswith('.part'):
            continue
        e = {'file': p.relative_to(data).as_posix(), 'bytes': p.stat().st_size, 'sha256': sha256(p)}
        if p.suffix == '.csv':
            with open(p, 'rb') as f:
                e['rows'] = sum(1 for _ in f) - 1
        files.append(e)
    out = {'data': data.name, 'created': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'files': files}
    t = data / TE_TMPL
    if t.exists():
        tm = pd.read_csv(t)
        out['template'] = {'rows': len(tm), 'envs': int(tm['Env'].nunique()), 'hybrids': int(tm['Hybrid'].nunique()),
                           'columns': list(tm.columns)}
    return out


def cmd_fetch(a):
    data = Path(a.data)
    data.mkdir(parents=True, exist_ok=True)
    if not a.skip_download:
        import gdown
        gdown.download_folder(url=DRIVE_FOLDER, output=str(data), quiet=False)
    m = manifest(data)
    dst = Path(a.out) / f'data_manifest_{data.name}.json'
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(m, indent=1), encoding='utf-8')
    log('manifest', dst, len(m['files']), 'files', m.get('template'))


STAMP_FILES = [TRAIT, TR_META, TR_WX, TR_EC, VCF, TE_TMPL, TE_META, TE_WX, TE_EC]


def data_stamp(data):
    D = Path(data)
    return {'data': D.name, 'sha256': {f: sha256(D / f) if (D / f).exists() else None for f in STAMP_FILES}}


def guard_work(a):
    """Bind the work folder to one data set. work/data.json holds the data folder name and the sha256 of every
    input file. A different data set with the same work folder stops with an error (cached genotypes and parts
    would otherwise be reused silently); only --refit together with --force clears the cache and re-binds."""
    work = Path(a.work)
    st = work / 'data.json'
    new = data_stamp(a.data)
    if new['sha256'][TRAIT] is None:
        sys.exit(f'ERROR: {Path(a.data) / TRAIT} not found; is --data the folder with Training_Data/?')
    cached = [p for p in (work / 'geno_thin.npz', work / 'parts', work / 'preds') if p.exists()]
    if st.exists():
        old = json.loads(st.read_text(encoding='utf-8'))
        if old['sha256'] == new['sha256']:
            return
        diff = [f for f in STAMP_FILES if old['sha256'].get(f) != new['sha256'].get(f)]
        why = f'work {work} was built from data "{old["data"]}"; --data "{new["data"]}" differs in {diff}'
    elif cached:
        if a.cmd == 'stamp':
            why = None
        else:
            why = (f'work {work} has cached files but no data.json; run `run.py stamp` with the data it was '
                   f'built from, or use a new --work folder')
    else:
        why = None
    if why is not None:
        if not (a.refit and a.force):
            sys.exit(f'ERROR: {why}. Use a new --work folder, or pass both --refit and --force to clear the cache.')
        import shutil
        for p in cached:
            shutil.rmtree(p) if p.is_dir() else p.unlink()
        (work / 'geno_thin.json').unlink(missing_ok=True)
        log('cleared cache in', work, 'for new data', new['data'], ':', why)
    work.mkdir(parents=True, exist_ok=True)
    st.write_text(json.dumps(new, indent=1), encoding='utf-8')
    log('stamped', st, new['data'])


def cmd_stamp(a):
    """Write work/data.json for a work folder built before the stamp existed (guard_work does the work)."""


def cmd_thin(a):
    src = Path(a.data) / VCF
    dst = Path(a.work) / 'geno_thin.npz'
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and not a.force:
        log('exists', dst)
        return
    code = {'0/0': 0, '0|0': 0, '0/1': 1, '1/0': 1, '0|1': 1, '1|0': 1, '1/1': 2, '1|1': 2}
    cols, sites, hyb, i = [], [], None, 0
    with gzip.open(src, 'rt') as f:
        for line in f:
            if line.startswith('##'):
                continue
            if line.startswith('#'):
                hyb = line.rstrip('\n').split('\t')[9:]
                continue
            i += 1
            if i % a.step:
                continue
            p = line.rstrip('\n').split('\t')
            v = np.array([code.get(x.split(':')[0], -1) for x in p[9:]], dtype=np.float32)
            v[v < 0] = np.nan
            m = np.nanmean(v) if np.isfinite(v).any() else np.nan
            if not np.isfinite(m):
                continue
            if min(m / 2, 1 - m / 2) < a.maf:
                continue
            v[np.isnan(v)] = m
            cols.append(v.astype(np.float16))
            sites.append(p[2])
    X = np.stack(cols, 1)
    np.savez_compressed(dst, X=X, hybrids=np.array(hyb), sites=np.array(sites))
    info = {'vcf': VCF, 'vcf_sha256': sha256(src), 'step': a.step, 'maf': a.maf, 'sites_read': i,
            'hybrids': int(X.shape[0]), 'markers': int(X.shape[1]), 'npz_sha256': sha256(dst)}
    (Path(a.work) / 'geno_thin.json').write_text(json.dumps(info, indent=1), encoding='utf-8')
    mf = Path(a.out) / f'data_manifest_{Path(a.data).name}.json'
    if mf.exists():
        m = json.loads(mf.read_text(encoding='utf-8'))
        m['thin'] = info
        mf.write_text(json.dumps(m, indent=1), encoding='utf-8')
    log('thin', info)


# ----------------------------------------------------------------------------- data context

def env_feats(ec_path, wx_path):
    ec = pd.read_csv(ec_path).set_index('Env')
    wx = pd.read_csv(wx_path)
    wx['Date'] = pd.to_datetime(wx['Date'].astype(str), format='%Y%m%d')
    wx['m'] = wx['Date'].dt.month
    wx = wx[wx['m'].between(5, 9)]
    agg = wx.groupby(['Env', 'm'])[WX_COLS].mean().unstack()
    agg.columns = [f'{x}_m{y}' for x, y in agg.columns]
    return ec.join(agg, how='outer')


def latlon(meta_path):
    m = pd.read_csv(meta_path)
    def col(prefix):
        c = [x for x in m.columns if x.startswith(prefix)]
        return pd.to_numeric(m[c[0]], errors='coerce') if c else pd.Series(np.nan, index=m.index)
    lat = col('Latitude_of_Field_Corner_#1').fillna(col('Weather_Station_Latitude'))
    lon = col('Longitude_of_Field_Corner_#1').fillna(col('Weather_Station_Longitude'))
    return pd.DataFrame({'lat': lat.values, 'lon': lon.values}, index=m['Env'].values)


class Ctx:
    """Everything that does not depend on the train/test split."""

    def __init__(self, data, work, fast=False, threads=4):
        from sklearn.decomposition import PCA
        from sklearn.cluster import KMeans
        D = Path(data)
        self.work = Path(work)
        self.fast = fast
        self.threads = threads
        self.refit = False
        tr = pd.read_csv(D / TRAIT, low_memory=False).dropna(subset=['Yield_Mg_ha'])
        ph = tr.groupby(['Env', 'Year', 'Hybrid'], as_index=False)['Yield_Mg_ha'].mean()
        ph = ph[ph.groupby('Env')['Hybrid'].transform('count') >= 10]
        g = ph.groupby('Env')['Yield_Mg_ha']
        ph['z'] = (ph['Yield_Mg_ha'] - g.transform('mean')) / g.transform('std')
        ph = ph.dropna(subset=['z'])
        ph['loc'] = ph['Env'].str.split('_').str[0]
        if not (self.work / 'geno_thin.npz').exists():
            sys.exit(f'ERROR: {self.work / "geno_thin.npz"} is missing; run `run.py thin` first')
        npz = np.load(self.work / 'geno_thin.npz', allow_pickle=False)
        self.Xraw = npz['X']
        X = self.Xraw.astype(np.float32)
        self.hyb = [str(h) for h in npz['hybrids']]
        X -= X.mean(0)
        X /= np.sqrt((X ** 2).mean(0).sum())
        self.X = X
        self.hidx = {h: i for i, h in enumerate(self.hyb)}
        self.K_lin = X @ X.T
        npc = min(20, X.shape[0] - 1, X.shape[1])
        self.pcs = pd.DataFrame(PCA(n_components=npc, random_state=0).fit_transform(X), index=self.hyb,
                                columns=[f'pc{i}' for i in range(npc)])
        Etr = env_feats(D / TR_EC, D / TR_WX)
        Ete = env_feats(D / TE_EC, D / TE_WX)
        ecols = [c for c in Etr.columns if c in Ete.columns]
        Eall = pd.concat([Etr[ecols], Ete[ecols]])
        Eall = Eall.loc[:, Eall.std() > 0]
        Eall = ((Eall - Eall.mean()) / Eall.std()).fillna(0)
        ne = min(10, Eall.shape[0] - 1, Eall.shape[1])
        self.Epc = pd.DataFrame(PCA(n_components=ne, random_state=0).fit_transform(Eall.values), index=Eall.index,
                                columns=[f'e{i}' for i in range(ne)])
        kcl = min(6, len(self.Epc))
        self.clus = pd.Series(KMeans(n_clusters=kcl, n_init=10, random_state=0).fit_predict(
            self.Epc[[f'e{i}' for i in range(min(6, ne))]].values), index=self.Epc.index)
        ll = pd.concat([latlon(D / TR_META), latlon(D / TE_META)])
        ll = ll[~ll.index.duplicated()]
        self.ll = ll
        ph = ph[ph['Hybrid'].isin(self.hidx)].reset_index(drop=True)
        self.ph = self.prep(ph)
        tm = pd.read_csv(D / TE_TMPL)
        self.template = tm
        self._cache = {}

    def prep(self, df):
        df = df.copy()
        df['loc'] = df['Env'].str.split('_').str[0]
        df['cl'] = df['Env'].map(self.clus).fillna(-1).astype(int)
        return df

    def idx(self, hybrids):
        return np.array([self.hidx[h] for h in hybrids])

    def kernel(self, name):
        if name in self._cache:
            return self._cache[name]
        if name == 'lin':
            K = self.K_lin
        elif name == 'arc':
            Xd = self.X.astype(np.float64)
            nrm = np.sqrt((Xd ** 2).sum(1))
            G = Xd @ Xd.T
            cos = np.clip(G / np.outer(nrm, nrm), -1.0, 1.0)
            th = np.arccos(cos)
            Ka = np.outer(nrm, nrm) * (np.sin(th) + (np.pi - th) * cos) / np.pi
            K = (Ka / np.mean(np.diag(Ka))).astype(np.float32)
        elif name == 'D':
            H = (np.abs(self.Xraw.astype(np.float32) - 1.0) < 0.25).astype(np.float32)
            H -= H.mean(0)
            KD = H @ H.T
            K = (KD / np.mean(np.diag(KD))).astype(np.float32)
        elif name.startswith('arcD'):
            K = (self.kernel('arc') + float(name[4:]) * self.kernel('D')).astype(np.float32)
        else:
            raise ValueError(name)
        self._cache[name] = K
        return K

    def eig(self, name, k):
        key = f'eig_{name}_{k}'
        if key in self._cache:
            return self._cache[key]
        K = self.kernel(name).astype(np.float64)
        n = K.shape[0]
        k = min(k, n - 1)
        w, V = eigh(K, subset_by_index=[n - k, n - 1])
        V = V[:, ::-1] * np.sqrt(np.maximum(w[::-1], 0))
        V *= np.sign(V[np.abs(V).argmax(0), np.arange(V.shape[1])])  # fixed sign
        self._cache[key] = V.astype(np.float32)
        return self._cache[key]

    def split(self, scheme, yr):
        ph = self.ph
        test = ph[ph['Year'] == yr].copy()
        if scheme == 'newcross':
            train = ph[(ph['Year'] != yr) & ~ph['Hybrid'].isin(set(test['Hybrid']))]
        elif scheme == 'dropyear':
            train = ph[ph['Year'] != yr]
        elif scheme == 'prevyears':
            train = ph[ph['Year'] < yr]
        else:
            raise ValueError(scheme)
        return train.reset_index(drop=True), test.reset_index(drop=True)

    def test2026(self):
        t = self.template[['Env', 'Hybrid']].copy()
        known = t['Hybrid'].isin(self.hidx).values
        tk = self.prep(t[known].reset_index(drop=True))
        tk['Year'] = 2026
        return self.ph, tk, known


# ----------------------------------------------------------------------------- model parts

def parent_design(hybrids, vocab):
    rows, cols = [], []
    for i, h in enumerate(hybrids):
        for p in par(h):
            j = vocab.get(p)
            if j is not None:
                rows.append(i)
                cols.append(j)
    return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(hybrids), len(vocab)))


def base_parts(C, kname, train, test, seedsets, lam=0.6, alpha_p=3.0, alpha_gxe=8.0, alpha_cl=8.0, lgb=True):
    """GBLUP (kernel kname) + parent GCA + parent x location / parent x env-cluster GxE + LightGBM with
    GCA/GBLUP features + shrunken observed mean for seen hybrids. Same model as v5 (kname='arc')."""
    from sklearn.linear_model import Ridge
    K = C.kernel(kname)
    hm = train.groupby('Hybrid')['z'].agg(['mean', 'count'])
    w = np.sqrt(hm['count'].values)
    it = C.idx(hm.index)
    uh = pd.unique(test['Hybrid'])
    ie = C.idx(uh)
    Ktt = K[np.ix_(it, it)].astype(np.float64)
    y = hm['mean'].values
    mu = np.average(y, weights=w)
    alpha = solve(Ktt + np.diag(lam / w), y - mu, assume_a='pos')
    pa_u = mu + K[np.ix_(ie, it)] @ alpha
    pa = pd.Series(pa_u, index=uh).reindex(test['Hybrid']).values
    pa_tr = mu + K[np.ix_(it, it)] @ alpha
    vocab = {}
    for h in hm.index:
        for p in par(h):
            vocab.setdefault(p, len(vocab))
    Xp = parent_design(hm.index, vocab)
    rp = Ridge(alpha=alpha_p).fit(Xp, y, sample_weight=w)
    Xpt = parent_design(test['Hybrid'].values, vocab)
    nseen = np.asarray(Xpt.sum(1)).ravel()
    pp = rp.predict(Xpt)
    gca_tr = pd.Series(rp.predict(Xp), index=hm.index)
    res = train['z'].values - train['Hybrid'].map(gca_tr).values
    nP = len(vocab)

    def gxe_design(df, key, levels):
        rows, cols = [], []
        for i, (h, l) in enumerate(zip(df['Hybrid'].values, df[key].values)):
            for p in par(h):
                j = vocab.get(p)
                if j is not None:
                    rows.append(i)
                    cols.append(levels[l] * nP + j)
        return sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(df), len(levels) * nP))

    locs = {l: i for i, l in enumerate(sorted(set(train['loc']) | set(test['loc'])))}
    rg = Ridge(alpha=alpha_gxe, fit_intercept=False).fit(gxe_design(train, 'loc', locs), res)
    pg = rg.predict(gxe_design(test, 'loc', locs))
    res2 = res - rg.predict(gxe_design(train, 'loc', locs))
    cls = {c: i for i, c in enumerate(sorted(set(train['cl']) | set(test['cl'])))}
    rc = Ridge(alpha=alpha_cl, fit_intercept=False).fit(gxe_design(train, 'cl', cls), res2)
    pcl = rc.predict(gxe_design(test, 'cl', cls))
    prior_tr = 0.5 * pa_tr + 0.5 * gca_tr.values
    k = 4.0
    blup = pd.Series((hm['mean'] * hm['count'] + k * prior_tr) / (hm['count'] + k), index=hm.index)
    out = pd.DataFrame({'gblup': pa, 'gca': np.where(nseen > 0, pp, pa), 'gxe': pg, 'gxecl': pcl,
                        'blup': test['Hybrid'].map(blup).values, 'nseen': nseen})
    if not lgb or not seedsets:
        return out
    gb_tr = pd.Series(pa_tr, index=hm.index)

    def build_X(df, gca, gb):
        Xf = C.pcs.loc[df['Hybrid']].reset_index(drop=True)
        E = C.Epc.reindex(df['Env']).reset_index(drop=True).fillna(0)
        Xf = pd.concat([Xf, E], axis=1)
        Xf['gca'] = gca
        Xf['gb'] = gb
        for i in range(5):
            for j in range(4):
                Xf[f'pc{i}xe{j}'] = Xf[f'pc{i}'] * Xf[f'e{j}']
        for j in range(4):
            Xf[f'gcaxe{j}'] = Xf['gca'] * Xf[f'e{j}']
        return Xf

    Xtr = build_X(train, train['Hybrid'].map(gca_tr).values, train['Hybrid'].map(gb_tr).values)
    Xte = build_X(test, np.where(nseen > 0, pp, np.nan), pa)
    for s in seedsets:
        preds = []
        for seed in range(3 * s, 3 * s + 3):
            m = lgb_model(seed, C.fast, C.threads)
            m.fit(Xtr, train['z'].values)
            preds.append(m.predict(Xte))
        out[f'lgb_s{s}'] = np.mean(preds, 0)
    return out


def env_gebv(C, train, kname='arc', lam=1.0, min_n=50, nfold=5):
    """Per training field: GBLUP on that field's z, GEBV for every genotyped hybrid, standardised.
    Returns U (hybrids x fields) and a field table with n, loc, state, year and a within-field CV r."""
    from sklearn.model_selection import KFold
    K = C.kernel(kname)
    cols, meta = [], []
    for e, d in train.groupby('Env', sort=True):
        if len(d) < min_n:
            continue
        it = C.idx(d['Hybrid'].values)
        y = d['z'].values - d['z'].values.mean()
        Ktt = K[np.ix_(it, it)].astype(np.float64)
        a = solve(Ktt + lam * np.eye(len(it)), y, assume_a='pos')
        u = K[:, it] @ a
        cols.append(zs(u).astype(np.float32))
        pred = np.zeros(len(it))
        for tri, tei in KFold(nfold, shuffle=True, random_state=0).split(it):
            yy = y[tri] - y[tri].mean()
            aa = solve(Ktt[np.ix_(tri, tri)] + lam * np.eye(len(tri)), yy, assume_a='pos')
            pred[tei] = Ktt[np.ix_(tei, tri)] @ aa
        rcv = float(np.corrcoef(pred, y)[0, 1]) if np.std(pred) > 0 else 0.0
        loc = e.split('_')[0]
        meta.append({'Env': e, 'n': len(d), 'loc': loc, 'state': loc[:2], 'Year': int(d['Year'].iloc[0]),
                     'rcv': rcv})
    return np.stack(cols, 1), pd.DataFrame(meta)


def env_sim(C, test_envs, train_envs):
    E = C.Epc
    nd = min(6, E.shape[1])
    a = E.reindex(test_envs).fillna(0).values[:, :nd]
    b = E.reindex(train_envs).fillna(0).values[:, :nd]
    d2 = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)
    return np.exp(-d2 / (np.median(d2, axis=1, keepdims=True) + 1e-9))


SITE_CFGS = {
    'site_n': dict(rel='n', sim=False),
    'site_nsim': dict(rel='n', sim=True),
    'site_cv': dict(rel='cv', sim=False),
    'site_cvsim': dict(rel='cv', sim=True),
}


def site_parts(C, U, meta, test, loc_mult=2.0, state_mult=2.0):
    """Location-weighted genetic effect: weighted mean of per-field GEBVs."""
    out = pd.DataFrame(index=range(len(test)))
    envs = sorted(test['Env'].unique())
    S = env_sim(C, envs, meta['Env'].values)
    hi = C.idx(test['Hybrid'].values)
    for name, cfg in SITE_CFGS.items():
        rel = meta['n'] / (meta['n'] + 50) if cfg['rel'] == 'n' else meta['rcv'].clip(lower=0.01)
        col = np.zeros(len(test))
        for k, e in enumerate(envs):
            loc = e.split('_')[0]
            w = rel.values * np.where(meta['loc'] == loc, loc_mult, 1.0) * np.where(meta['state'] == loc[:2],
                                                                                     state_mult, 1.0)
            if cfg['sim']:
                w = w * S[k]
            m = (test['Env'] == e).values
            col[m] = U[hi[m]] @ w / w.sum()
        out[name] = col
    return out


FA_K = [1, 2, 3, 4, 6]
FA_A = [0.0, 0.5, 1.0]


def fa_parts(C, U, meta, test):
    """Factor-analytic line: weighted SVD of the field GEBV matrix; test-field loadings from same-location
    fields (share a) and a ridge on environment covariates (share 1-a)."""
    from sklearn.linear_model import Ridge
    rel = meta['rcv'].clip(lower=0.01).values
    sw = np.sqrt(rel)
    A, s, Bt = np.linalg.svd(U * sw[None, :], full_matrices=False)
    envs = sorted(test['Env'].unique())
    cov = pd.concat([C.Epc, C.ll[['lat', 'lon']]], axis=1)
    cov = cov.reindex(list(meta['Env']) + envs)
    cov = cov.fillna(cov.mean()).fillna(0)
    cov = (cov - cov.mean()) / (cov.std() + 1e-9)
    Ztr = cov.loc[meta['Env']].values
    Zte = cov.loc[envs].values
    hi = C.idx(test['Hybrid'].values)
    out = pd.DataFrame(index=range(len(test)))
    for k in FA_K:
        k = min(k, len(s))
        F = A[:, :k] * s[:k]
        L = Bt[:k].T / sw[:, None]  # field loadings, U[:, j] ~ F @ L[j]
        rr = Ridge(alpha=1.0).fit(Ztr, L, sample_weight=rel)
        Lr = np.asarray(rr.predict(Zte)).reshape(len(envs), -1)
        for a in FA_A:
            col = np.zeros(len(test))
            for i, e in enumerate(envs):
                loc = e.split('_')[0]
                same = (meta['loc'] == loc).values
                lam = Lr[i]
                if a > 0 and same.any():
                    lam = a * np.average(L[same], axis=0, weights=rel[same]) + (1 - a) * Lr[i]
                m = (test['Env'] == e).values
                col[m] = F[hi[m]] @ lam
            out[f'fa_k{k}_a{a}'] = col
    return out


RN_ALPHA = [10.0, 100.0, 1000.0, 10000.0]


def rn_parts(C, train, test, n_g=200, n_e=10, chunk=20000):
    """Low-rank reaction norm (the fallback of the fa line, plan C2): ridge on the top n_g eigenvectors of the
    arc-cosine kernel (scaled by sqrt eigenvalue) and their products with n_e standardised environment PCs, i.e. a
    rank-limited version of the genomic x environment kernel product. Fitted on row-level z of all training years."""
    V = C.eig('arc', n_g).astype(np.float64)
    n_g = V.shape[1]
    E = C.Epc.iloc[:, :n_e]
    E = ((E - E.mean()) / (E.std() + 1e-9)).astype(float)
    n_e = E.shape[1]

    def feats(df, lo, hi):
        G = V[C.idx(df['Hybrid'].values[lo:hi])]
        Ee = E.reindex(df['Env'].values[lo:hi]).fillna(0).values
        return np.concatenate([G, (G[:, :, None] * Ee[:, None, :]).reshape(len(G), -1)], 1)

    p = n_g * (1 + n_e)
    XtX, Xty = np.zeros((p, p)), np.zeros(p)
    y = train['z'].values.astype(float)
    for lo in range(0, len(train), chunk):
        X = feats(train, lo, lo + chunk)
        XtX += X.T @ X
        Xty += X.T @ y[lo:lo + chunk]
    Xte = np.concatenate([feats(test, lo, lo + chunk) for lo in range(0, len(test), chunk)], 0)
    out = pd.DataFrame(index=range(len(test)))
    for al in RN_ALPHA:
        beta = solve(XtX + al * np.eye(p), Xty, assume_a='pos')
        out[f'rn_a{al:g}'] = Xte @ beta
    return out


def parent_means(train, df, m=5.0):
    """Leave-hybrid-out mean z of each parent (either side) in the training rows, shrunk to 0 by m rows."""
    S, N = {}, {}
    hs = train.groupby('Hybrid')['z'].agg(['sum', 'count'])
    for h, r in hs.iterrows():
        for p in set(par(h)):
            S[p] = S.get(p, 0.0) + r['sum']
            N[p] = N.get(p, 0) + r['count']
    hsum = df['Hybrid'].map(hs['sum']).fillna(0).values
    hcnt = df['Hybrid'].map(hs['count']).fillna(0).values
    out = {}
    for side in (0, 1):
        ps = [par(h)[side] for h in df['Hybrid'].values]
        s = np.array([S.get(p, 0.0) for p in ps]) - hsum
        n = np.array([N.get(p, 0) for p in ps]) - hcnt
        out[f'p{side + 1}_mean'] = s / (n + m)
        out[f'p{side + 1}_n'] = n
    return pd.DataFrame(out)


def lgbsolo_parts(C, train, test, seedsets, n_add=80, n_dom=30):
    """igorkf-style LightGBM alone: GRM eigenvectors (additive + dominance), parent means, environment."""
    Va = C.eig('lin', n_add)
    Vd = C.eig('D', n_dom)

    def build(df, ref):
        hi = C.idx(df['Hybrid'].values)
        Xf = pd.DataFrame(Va[hi], columns=[f'a{i}' for i in range(Va.shape[1])])
        Xf = pd.concat([Xf, pd.DataFrame(Vd[hi], columns=[f'd{i}' for i in range(Vd.shape[1])])], axis=1)
        Xf = pd.concat([Xf, parent_means(ref, df)], axis=1)
        E = C.Epc.reindex(df['Env']).reset_index(drop=True).fillna(0)
        L = C.ll.reindex(df['Env']).reset_index(drop=True)
        Xf = pd.concat([Xf, E, L], axis=1)
        for i in range(5):
            for j in range(4):
                Xf[f'a{i}xe{j}'] = Xf[f'a{i}'] * Xf[f'e{j}']
        for s in ('p1_mean', 'p2_mean'):
            for j in range(4):
                Xf[f'{s}xe{j}'] = Xf[s] * Xf[f'e{j}']
        return Xf

    Xtr = build(train, train)
    Xte = build(test, train)
    out = pd.DataFrame(index=range(len(test)))
    for s in seedsets:
        preds = []
        for seed in range(3 * s, 3 * s + 3):
            m = lgb_model(seed, C.fast, C.threads)
            m.fit(Xtr, train['z'].values)
            preds.append(m.predict(Xte))
        out[f'lgbsolo_s{s}'] = np.mean(preds, 0)
    return out


# ----------------------------------------------------------------------------- part cache

PARTSETS = ['base_arc', 'base_dom', 'site', 'fa', 'rn', 'lgbsolo']


def part_path(C, scheme, yr, ps):
    return C.work / 'parts' / scheme / str(yr) / f'{ps}.pkl'


def get_parts(C, scheme, yr, partsets, seedsets=(0,), force=False):
    """Compute (or load) the cached parts of one fold. Returns test frame with all requested part columns."""
    if scheme == 'test':
        train, test, _ = C.test2026()
    else:
        train, test = C.split(scheme, yr)
    out = test[['Env', 'Year', 'Hybrid', 'loc', 'cl'] + (['z'] if 'z' in test else [])].copy()
    out['seen'] = test['Hybrid'].isin(set(train['Hybrid'])).values
    U = meta = None
    for ps in partsets:
        p = part_path(C, scheme, yr, ps)
        df = pd.read_pickle(p) if p.exists() and not (force or C.refit) else None
        need = []
        if ps in ('base_arc', 'base_dom', 'lgbsolo'):
            pre = 'lgbsolo_s' if ps == 'lgbsolo' else 'lgb_s'
            need = [s for s in seedsets if df is None or f'{pre}{s}' not in df]
        if df is None or need:
            t0 = time.time()
            if ps in ('base_arc', 'base_dom'):
                new = base_parts(C, 'arc' if ps == 'base_arc' else 'arcD0.25', train, test, need)
                if df is not None:
                    new = pd.concat([df, new[[c for c in new if c.startswith('lgb_s')]]], axis=1)
            elif ps == 'lgbsolo':
                new = lgbsolo_parts(C, train, test, need)
                if df is not None:
                    new = pd.concat([df, new], axis=1)
            elif ps == 'rn':
                new = rn_parts(C, train, test)
            else:
                if U is None:
                    U, meta = env_gebv(C, train, min_n=10 if C.fast else 50)
                new = site_parts(C, U, meta, test) if ps == 'site' else fa_parts(C, U, meta, test)
            p.parent.mkdir(parents=True, exist_ok=True)
            new.to_pickle(p)
            df = new
            log(f'parts {scheme} {yr} {ps} seeds={need} {time.time() - t0:.0f}s')
        pref = 'dom_' if ps == 'base_dom' else ''
        for c in df.columns:
            out[pref + c] = df[c].values
    return out


# ----------------------------------------------------------------------------- lines

def seen_mix(base, blup, wb, mode='v5', scale=None):
    """Mix the shrunken observed mean (blup) into the score of hybrids already tested in training.
    mode 'v5': as in v5. 'zseen': standardise blup over the seen rows only. 'rel': as 'zseen', then the seen and
    unseen groups are each standardised and multiplied by their expected accuracy (scale = [seen, unseen]), so the
    spread of each group follows how much we know about it."""
    seen = ~np.isnan(blup)
    base = np.asarray(base, dtype=float)
    out = base.copy()
    if not seen.any() or wb <= 0:
        return out
    if mode == 'v5':
        out[seen] = wb * zs(np.where(seen, blup, 0))[seen] + (1 - wb) * base[seen]
    elif mode in ('zseen', 'rel'):
        out[seen] = wb * zs(blup[seen]) + (1 - wb) * base[seen]
        if mode == 'rel' and (~seen).sum() > 1:
            cs, cu = scale or (1.0, 1.0)
            out[seen] = cs * zs(out[seen])
            out[~seen] = cu * zs(out[~seen])
    else:
        raise ValueError(mode)
    return out


def blend_main(P, pre='', seedset=0, wr=0.2, wl=0.4, wx=0.4, cl=1.0, wb=0.6, mode='v5', site=None, ws=0.0,
               scale=None):
    gx = P[pre + 'gca'] + P[pre + 'gxe'] + cl * P[pre + 'gxecl']
    base = wr * zs(P[pre + 'gblup']) + wl * zs(P[f'{pre}lgb_s{seedset}']) + wx * zs(gx)
    if site is not None and ws > 0:
        base = (1 - ws) * base + ws * zs(P[site])
    blup = P['dom_blup'].values if pre == 'dom_' else P['blup'].values
    return seen_mix(base, blup, wb, mode, scale)


def line_score(P, line, cfg, seedset=0):
    """Return the score column of one model line from the fold's parts."""
    wb = cfg['seen_weight']
    mode = cfg['seen_mode']
    sc = cfg.get('seen_scale')
    if line == 'main_v5':
        return blend_main(P, '', seedset)
    if line in ('main', 'main_arc'):
        # main_arc: v5 blend on the arc-cosine kernel + site part (main until 12/11).
        # main: the same with the blend's GBLUP/parts taken from base_dom when cfg['main_base'] == 'dom'.
        pre = 'dom_' if line == 'main' and cfg.get('main_base', 'arc') == 'dom' else ''
        return blend_main(P, pre, seedset, wb=wb, mode=mode, site=cfg['main_site'], ws=cfg['main_site_weight'],
                          scale=sc)
    if line == 'dom':
        return blend_main(P, 'dom_', seedset, wb=wb, mode=mode, scale=sc)
    if line == 'site':
        return seen_mix(zs(P[cfg['site']]), P['blup'].values, wb, mode, sc)
    if line == 'fa':
        return seen_mix(zs(P[cfg['fa']]), P['blup'].values, wb, mode, sc)
    if line == 'lgb':
        return seen_mix(zs(P[f'lgbsolo_s{seedset}']), P['blup'].values, wb, mode, sc)
    if line == 'ens':
        e = P['Env'].values
        parts = [P['gblup'], P['gca'] + P['gxe'] + P['gxecl'], P[f'lgb_s{seedset}'], P[cfg['site']], P[cfg['fa']],
                 P['dom_gblup']]
        base = np.mean([zs_by(x, e) for x in parts], 0)
        return seen_mix(zs(base), P['blup'].values, wb, mode, sc)
    if line in P:
        return zs(P[line])
    raise ValueError(line)


LINE_PARTS = {'main_v5': ['base_arc'], 'main': ['base_arc', 'base_dom', 'site'], 'main_arc': ['base_arc', 'site'],
              'dom': ['base_arc', 'base_dom'],
              'site': ['base_arc', 'site'], 'fa': ['base_arc', 'fa', 'rn'], 'lgb': ['base_arc', 'lgbsolo'],
              'ens': ['base_arc', 'base_dom', 'site', 'fa', 'rn']}


SEEDED = ('main_v5', 'main', 'main_arc', 'dom', 'lgb', 'ens')


def seed_cols(line, cfg, s):
    """LightGBM columns a line needs for seed set s (lines without LightGBM need none)."""
    if line not in SEEDED:
        return []
    if line == 'lgb':
        return [f'lgbsolo_s{s}']
    if line == 'dom' or (line == 'main' and cfg.get('main_base', 'arc') == 'dom'):
        return [f'lgb_s{s}', f'dom_lgb_s{s}']
    return [f'lgb_s{s}']


def env_rs(df, col, mask=None):
    d0 = df if mask is None else df[np.asarray(mask)]
    rs = {}
    for e, d in d0.groupby('Env'):
        if len(d) >= 5 and d[col].std() > 0 and d['z'].std() > 0:
            rs[e] = float(np.corrcoef(d['z'], d[col])[0, 1])
    return rs


def subsets(P, scheme):
    """Scoring subsets: (a) both parents seen / (b) all for newcross; all + seen/unseen groups otherwise."""
    if scheme == 'newcross':
        return {'a': P['nseen'].values >= 2, 'b': None}
    s = P['seen'].values
    key = {'dropyear': 'c', 'prevyears': 'd'}[scheme]
    return {key: None, key + '_seen': s, key + '_unseen': ~s}


# ----------------------------------------------------------------------------- cv / predict

def cmd_cv(a):
    C = Ctx(a.data, a.work, a.fast, a.threads)
    C.refit = a.refit
    cfg = load_cfg(a.config)
    lines = a.lines.split(',')
    seedsets = [int(s) for s in a.seedsets.split(',')]
    for scheme in a.schemes.split(','):
        years = [int(y) for y in a.years.split(',')] if a.years else SCHEMES[scheme]
        for yr in years:
            ps = sorted({p for l in lines for p in LINE_PARTS.get(l, ['base_arc', 'site', 'fa', 'lgbsolo'])},
                        key=PARTSETS.index)
            P = get_parts(C, scheme, yr, ps, seedsets)
            msg = []
            for l in lines:
                for s in (seedsets if l in SEEDED else seedsets[:1]):
                    P['_s'] = line_score(P, l, cfg, s)
                    for sk, m in subsets(P, scheme).items():
                        rs = env_rs(P, '_s', m)
                        msg.append(f'{l}/s{s}/{sk}={np.mean(list(rs.values())):.4f}')
            log(scheme, yr, ' '.join(msg))


def scale_to_yield(C, s, cfg, k=None):
    """Map the score (global SD 1) to Mg/ha: mean + k x (average within-field SD) x score, 2022-2025 fields.
    A linear map leaves the within-field r unchanged; k = cfg['score_sd'] (0.5) keeps the lowest predictions of
    long-tested low-yield checks above the 0.1 floor instead of clipping them (B4). main_v5 keeps k = 1."""
    rec = C.ph[C.ph['Year'] >= 2022]
    mu = rec['Yield_Mg_ha'].mean()
    sd = rec.groupby('Env')['Yield_Mg_ha'].std().mean()
    return mu + sd * (cfg.get('score_sd', 1.0) if k is None else k) * s


def cmd_predict(a):
    C = Ctx(a.data, a.work, a.fast, a.threads)
    C.refit = a.refit
    cfg = load_cfg(a.config)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pdir = C.work / 'preds' / 'test'
    pdir.mkdir(parents=True, exist_ok=True)
    lines = a.lines.split(',')
    ps = sorted({p for l in lines for p in LINE_PARTS[l]}, key=PARTSETS.index)
    P = get_parts(C, 'test', 2026, ps, [0])
    _, tk, known = C.test2026()
    for l in lines:
        s = line_score(P, l, cfg, 0)
        t = C.template[['Env', 'Hybrid']].copy()
        z = np.zeros(len(t))
        z[known] = s
        if l == 'main_v5':
            t['Yield_Mg_ha'] = np.clip(scale_to_yield(C, z, cfg, k=1.0), 1.0, None).round(4)
        else:
            t['Yield_Mg_ha'] = np.clip(scale_to_yield(C, z, cfg), cfg['clip_low'], None).round(4)
        fn = out / f'submission_{l}.csv'
        t.to_csv(fn, index=False, lineterminator='\n')
        pd.DataFrame({'Env': P['Env'], 'Hybrid': P['Hybrid'], 'score': s}).to_csv(pdir / f'{l}.csv', index=False)
        log('wrote', fn, len(t), 'filled_without_genotype', int((~known).sum()), 'sha256', sha256(fn)[:16])


# ----------------------------------------------------------------------------- check

def check_csv(path, template, clip_low):
    s = pd.read_csv(path)
    t = template
    res = {'file': str(path), 'rows': len(s), 'template_rows': len(t)}
    res['columns_match'] = list(s.columns) == ['Env', 'Hybrid', 'Yield_Mg_ha']
    res['order_match'] = len(s) == len(t) and bool((s['Env'].values == t['Env'].values).all() and
                                                   (s['Hybrid'].values == t['Hybrid'].values).all())
    y = pd.to_numeric(s['Yield_Mg_ha'], errors='coerce')
    res['blank_or_nan'] = int(y.isna().sum())
    res['inf'] = int(np.isinf(y).sum())
    res['min'] = float(y.min())
    res['max'] = float(y.max())
    res['in_range_0.1_25'] = bool(((y >= 0.1) & (y <= 25)).all())
    sd = s.assign(y=y).groupby('Env')['y'].std()
    res['envs'] = int(sd.size)
    res['envs_zero_sd'] = int((sd.fillna(0) <= 0).sum())
    res['at_clip_low'] = int((y <= clip_low + 1e-9).sum())
    res['sha256'] = sha256(path)
    res['ok'] = bool(res['columns_match'] and res['order_match'] and res['blank_or_nan'] == 0 and res['inf'] == 0
                     and res['in_range_0.1_25'] and res['envs_zero_sd'] == 0)
    return res


def cmd_check(a):
    t = pd.read_csv(Path(a.data) / TE_TMPL)
    cfg = load_cfg(a.config)
    known = set(np.load(Path(a.work) / 'geno_thin.npz', allow_pickle=False)['hybrids'].astype(str))
    ok = True
    for f in a.files:
        r = check_csv(f, t, cfg['clip_low'])
        r['rows_without_genotype'] = int((~t['Hybrid'].isin(known)).sum())
        print(json.dumps(r))
        ok &= r['ok']
    sys.exit(0 if ok else 1)


# ----------------------------------------------------------------------------- report / compare / blend

def collect(C, cfg, lines, schemes, seedsets):
    """Score every cached fold: {(line, seedset, subset, year): {env: r}}."""
    R = {}
    for scheme in schemes:
        for yr in SCHEMES[scheme]:
            ps = sorted({p for l in lines for p in LINE_PARTS[l]}, key=PARTSETS.index)
            if not all(part_path(C, scheme, yr, p).exists() for p in ps):
                continue
            P = get_parts(C, scheme, yr, ps, [])
            for l in lines:
                for s in seedsets:
                    if any(c not in P for c in seed_cols(l, cfg, s)):
                        continue
                    P['_s'] = line_score(P, l, cfg, s)
                    for sk, m in subsets(P, scheme).items():
                        R[(l, s, sk, yr)] = env_rs(P, '_s', m)
    return R


def summarize(R):
    S = {}
    for (l, s, sk, yr), rs in R.items():
        S.setdefault((l, s, sk), {})[yr] = float(np.mean(list(rs.values()))) if rs else float('nan')
    out = {}
    for (l, s, sk), ys in S.items():
        v = [ys[y] for y in sorted(ys)]
        out[(l, s, sk)] = dict({str(y): round(ys[y], 4) for y in sorted(ys)}, mean=round(float(np.mean(v)), 4),
                               min=round(float(np.min(v)), 4))
    return out


def bootstrap(Ra, Rb, n=2000, seed=0):
    keys = [k for k in Ra if k in Rb]
    d = np.array([Rb[k] - Ra[k] for k in keys])
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, len(d), size=(n, len(d)))].mean(1)
    return {'fields': len(d), 'diff': round(float(d.mean()), 4), 'lo90': round(float(np.quantile(bs, 0.05)), 4),
            'hi90': round(float(np.quantile(bs, 0.95)), 4), 'p_pos': round(float((bs > 0).mean()), 3)}


def pooled(R, line, s, sk):
    out = {}
    for (l, ss, k, yr), rs in R.items():
        if l == line and ss == s and k == sk:
            out.update({(yr, e): r for e, r in rs.items()})
    return out


def cmd_compare(a):
    C = Ctx(a.data, a.work, a.fast, a.threads)
    cfg = load_cfg(a.config)
    R = collect(C, cfg, [a.a.split('/')[0], a.b.split('/')[0]], [a.scheme], [0, 1, 2])
    la, sa = a.a.split('/') if '/' in a.a else (a.a, '0')
    lb, sb = a.b.split('/') if '/' in a.b else (a.b, '0')
    print(json.dumps(bootstrap(pooled(R, la, int(sa), a.subset), pooled(R, lb, int(sb), a.subset))))


def line_corr(frames, lines, cfg, seedset=0):
    """Mean over fields of the within-field correlation between lines."""
    M = np.zeros((len(lines), len(lines)))
    n = 0
    for P in frames:
        sc = {l: line_score(P, l, cfg, seedset) for l in lines}
        for e, idx in P.groupby('Env').indices.items():
            if len(idx) < 5:
                continue
            V = np.array([sc[l][idx] for l in lines])
            if (V.std(1) == 0).any():
                continue
            M += np.corrcoef(V)
            n += 1
    return pd.DataFrame(M / max(n, 1), index=lines, columns=lines).round(3)


def cmd_report(a):
    C = Ctx(a.data, a.work, a.fast, a.threads)
    cfg = load_cfg(a.config)
    lines = a.lines.split(',')
    R = collect(C, cfg, lines, list(SCHEMES), [0, 1, 2])
    S = summarize(R)
    out = Path(a.out)
    js = {'commit': code_commit(), 'created': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'data': Path(a.data).name,
          'config': cfg, 'results': {f'{l}/s{s}/{sk}': v for (l, s, sk), v in sorted(S.items())}}
    # seed spread delta per line on (a)
    delta = {}
    for l in lines:
        ms = [S[(l, s, 'a')]['mean'] for s in (0, 1, 2) if (l, s, 'a') in S]
        if len(ms) > 1:
            delta[l] = round(max(ms) - min(ms), 4)
    js['seed_delta_a'] = delta
    comps = {}
    for x, y in [tuple(p.split(':')) for p in a.pairs.split(',') if p]:
        for sk in ('a', 'b', 'c'):
            lx, sx = x.split('/')
            ly, sy = y.split('/')
            px, py = pooled(R, lx, int(sx), sk), pooled(R, ly, int(sy), sk)
            if px and py:
                comps[f'{x} -> {y} ({sk})'] = bootstrap(px, py)
    js['bootstrap'] = comps
    (out / 'cv_rework.json').write_text(json.dumps(js, indent=1), encoding='utf-8')
    rows = ['# Validation table (run.py report)', '',
            f'commit `{js["commit"]}`, data `{js["data"]}`, created {js["created"]}', '',
            'r = mean over fields of the within-field Pearson r (fields with >= 5 hybrids). '
            '(a) newcross, both parents seen; (b) newcross, all hybrids; (c) held-out year dropped only, all hybrids '
            '(c_seen / c_unseen: hybrids seen / not seen in training); (d) earlier years only.', '',
            '| line | seeds | subset | 2022 | 2023 | 2024 | 2025 | mean | min |', '|---|---|---|---|---|---|---|---|---|']
    order = {l: i for i, l in enumerate(lines)}
    for (l, s, sk), v in sorted(S.items(), key=lambda kv: (kv[0][2], order.get(kv[0][0], 99), kv[0][1])):
        cells = []
        for y in ('2022', '2023', '2024', '2025'):
            c = f'{v[y]:.4f}' if y in v else ''
            cells.append(f'**{c}**' if y == '2025' and c else c)
        rows.append(f'| {l} | s{s} | {sk} | ' + ' | '.join(cells) + f' | {v["mean"]:.4f} | {v["min"]:.4f} |')
    rows += ['', '## Seed spread on (a) (max - min of the 4-year mean over 3 seed sets)', '']
    rows += [f'- {l}: delta = {d}' for l, d in delta.items()]
    rows += ['', '## Paired bootstrap over fields (2,000 resamples, fields of all years pooled)', '',
             '| comparison | fields | mean diff | 90% interval | share > 0 |', '|---|---|---|---|---|']
    rows += [f'| {k} | {v["fields"]} | {v["diff"]:+.4f} | [{v["lo90"]:+.4f}, {v["hi90"]:+.4f}] | {v["p_pos"]} |'
             for k, v in comps.items()]
    (out / 'cv_table.md').write_text('\n'.join(rows) + '\n', encoding='utf-8')
    log('wrote', out / 'cv_table.md', out / 'cv_rework.json')
    # line correlations (validation folds of newcross and the 2026 test)
    cl = [l for l in a.corr_lines.split(',') if l]
    if cl:
        ps = sorted({p for l in cl for p in LINE_PARTS[l]}, key=PARTSETS.index)
        frames = [get_parts(C, 'newcross', y, ps, []) for y in SCHEMES['newcross']
                  if all(part_path(C, 'newcross', y, p).exists() for p in ps)]
        txt = ['# Within-field correlation between lines (mean over fields)', '',
               f'commit `{js["commit"]}`', '', '## Validation (newcross, 2022-2025)', '',
               line_corr(frames, cl, cfg).to_markdown()]
        if all(part_path(C, 'test', 2026, p).exists() for p in ps):
            txt += ['', '## 2026 test predictions', '', line_corr([get_parts(C, 'test', 2026, ps, [])], cl, cfg).to_markdown()]
        (out / 'line_corr.md').write_text('\n'.join(txt) + '\n', encoding='utf-8')
        log('wrote', out / 'line_corr.md')


def s5_weights(rbar, Cs, grid=20):
    """Maximise mean_e (w.rbar)/sqrt(w' C_e w) over the simplex (grid search, 4 lines)."""
    k = len(rbar)
    best, bw = -1, None
    from itertools import product
    for c in product(range(grid + 1), repeat=k - 1):
        if sum(c) > grid:
            continue
        w = np.array(list(c) + [grid - sum(c)], dtype=float) / grid
        v = np.mean([(w @ rbar) / np.sqrt(max(w @ Ce @ w, 1e-12)) for Ce in Cs])
        if v > best:
            best, bw = v, w
    return bw, best


S5_RULES = ('equal', 'half', 'wstar')


def s5_mix(rule, w):
    """Submitted S5 weights under the rule fixed by the dry-run: equal weights, 0.5 x equal + 0.5 x w*, or w* alone."""
    if rule not in S5_RULES:
        sys.exit(f'ERROR: config s5_rule must be one of {S5_RULES}, got {rule!r}')
    eq = np.ones(len(w)) / len(w)
    return {'equal': eq, 'half': 0.5 * eq + 0.5 * w, 'wstar': np.asarray(w, dtype=float)}[rule]


def cmd_blend(a):
    """D3 dry-run of the S5 weighting, or S5 weights from leaderboard scores (--scores)."""
    C = Ctx(a.data, a.work, a.fast, a.threads)
    cfg = load_cfg(a.config)
    lines = a.lines.split(',')
    ps = sorted({p for l in lines for p in LINE_PARTS[l]}, key=PARTSETS.index)

    def fold(scheme, yr, sub='b'):
        """Scores of the lines standardised within field, and the within-field correlation matrices. sub='a' keeps
        only the rows whose two parents are in training (the scores are computed on the whole fold first)."""
        P = get_parts(C, scheme, yr, ps, [])
        S = [line_score(P, l, cfg, 0) for l in lines]
        if sub == 'a':
            m = P['nseen'].values >= 2
            P, S = P[m].reset_index(drop=True), [np.asarray(s)[m] for s in S]
        Z = np.array([zs_by(s, P['Env'].values) for s in S])
        Cs = [np.corrcoef(Z[:, idx]) for e, idx in P.groupby('Env').indices.items()
              if len(idx) >= 5 and (Z[:, idx].std(1) > 0).all()]
        return P, Z, Cs

    if a.scores:
        rbar = np.array([float(x) for x in a.scores.split(',')])
        P, Z, Cs = fold('test', 2026)
        w, v = s5_weights(rbar, Cs)
        wf = s5_mix(cfg['s5_rule'], w)
        s = zs(wf @ Z)
        t = C.template[['Env', 'Hybrid']].copy()
        _, _, known = C.test2026()
        z = np.zeros(len(t))
        z[known] = s
        t['Yield_Mg_ha'] = np.clip(scale_to_yield(C, z, cfg), cfg['clip_low'], None).round(4)
        fn = Path(a.out) / 'submission_s5.csv'
        t.to_csv(fn, index=False, lineterminator='\n')
        print(json.dumps({'lines': lines, 'rbar': rbar.tolist(), 'w_star': w.tolist(), 'rule': cfg['s5_rule'],
                          'weights': wf.tolist(), 'approx': round(v, 4), 'file': str(fn), 'sha256': sha256(fn)}))
        return
    rows = ['# S5 weighting dry-run (D3)', '', f'commit `{code_commit()}`, lines {lines}, newcross folds', '',
            'Each year: the local r of the 4 lines stands in for the leaderboard score; w* maximises '
            'mean_e[(w.r)/sqrt(w C_e w)]. Candidates for S5: equal weights, half = 0.5 x equal + 0.5 x w*, w* only. '
            'Table (b) replays this on all hybrids of the held-out year, table (a) on the hybrids whose two parents '
            'are in training (local r, C_e and the blended r all on those rows).']
    head = ['| year | best single | equal | half | w* only | approx of w* | weights w* |', '|---|---|---|---|---|---|---|']
    title = {'b': '## (b) newcross, all hybrids', 'a': '## (a) newcross, both parents seen'}
    tabs = {}
    for sub in ('b', 'a'):
        rows += ['', title[sub], ''] + head
        agg = []
        for yr in SCHEMES['newcross']:
            P, Z, Cs = fold('newcross', yr, sub)
            if not Cs:
                rows.append(f'| {yr} | no field with >= 5 rows | | | | | |')
                continue
            rl = [np.mean(list(env_rs(P.assign(_s=Z[i]), '_s').values())) for i in range(len(lines))]
            w, v = s5_weights(np.array(rl), Cs)

            def r_of(wv):
                return np.mean(list(env_rs(P.assign(_s=wv @ Z), '_s').values()))
            res = [max(rl), r_of(s5_mix('equal', w)), r_of(s5_mix('half', w)), r_of(s5_mix('wstar', w)), v]
            agg.append(res)
            rows.append(f'| {yr} | ' + ' | '.join(f'{x:.4f}' for x in res) + ' | ' + ', '.join(f'{x:.2f}' for x in w) + ' |')
        if agg:
            rows.append('| mean | ' + ' | '.join(f'{x:.4f}' for x in np.mean(agg, 0)) + ' | |')
        tabs[sub] = agg
    # D3: the weighting (half) is used only if it beats equal weights on (b) in >= 3 of 4 years and on the mean.
    # w* alone replaces half only if, on (b), it beats half in >= 3 years and on the mean, and its (a) mean is not
    # below that of half. Both conditions were fixed before any leaderboard score of S2-S4 was seen.
    B, A = tabs['b'], tabs['a']
    mb = np.mean(B, 0) if B else np.full(5, np.nan)
    ma = np.mean(A, 0) if A else np.full(5, np.nan)
    wins_h = sum(r[2] > r[1] for r in B)
    wins_w = sum(r[3] > r[2] for r in B)
    rule = 'half' if wins_h >= 3 and mb[2] > mb[1] else 'equal'
    w_ok = rule == 'half' and wins_w >= 3 and mb[3] > mb[2] and bool(A) and ma[3] >= ma[2]
    if w_ok:
        rule = 'wstar'
    rows += ['', f'half beats equal weights on (b) in {wins_h} of {len(B)} years; mean {mb[2]:.4f} vs {mb[1]:.4f}. '
             f'w* only beats half on (b) in {wins_w} of {len(B)} years; mean {mb[3]:.4f} vs {mb[2]:.4f}; '
             f'on (a) the mean of w* only is {ma[3]:.4f} vs {ma[2]:.4f} for half.', '',
             f'Rule chosen: **{rule}** (the weighting is used only if half beats equal weights on (b) in >= 3 of 4 '
             'years and on the mean; w* only replaces half only if it beats half on (b) in >= 3 of 4 years and on the '
             'mean and its (a) mean is not below that of half).']
    (Path(a.out) / 's5_dryrun.md').write_text('\n'.join(rows) + '\n', encoding='utf-8')
    log('s5 dry-run', rule, 'b', mb.round(4).tolist(), 'a', ma.round(4).tolist())


# ----------------------------------------------------------------------------- diag

def cmd_diag(a):
    C = Ctx(a.data, a.work, a.fast, a.threads)
    cfg = load_cfg(a.config)
    out = Path(a.out)
    rows = ['# 2025 diagnostics (B3)', '', f'commit `{code_commit()}`; newcross folds; r on all hybrids of the field.', '']
    tabs = {}
    for yr in (2024, 2025):
        P = get_parts(C, 'newcross', yr, ['base_arc'], [])
        P['gx'] = P['gca'] + P['gxe'] + P['gxecl']
        P['main_v5'] = line_score(P, 'main_v5', cfg, 0)
        P['p2'] = P['Hybrid'].map(lambda h: par(h)[1])
        rec = []
        for e, d in P.groupby('Env'):
            if len(d) < 5:
                continue
            r = lambda c: float(np.corrcoef(d['z'], d[c])[0, 1]) if d[c].std() > 0 else np.nan
            ym = C.ph[C.ph['Env'] == e]['Yield_Mg_ha']
            rec.append({'Env': e, 'rows': len(d), 'both_par_seen': round(float((d['nseen'] >= 2).mean()), 2),
                        'top_P2': d['p2'].value_counts().index[0], 'top_P2_share': round(float(d['p2'].value_counts(normalize=True).iloc[0]), 2),
                        'yield_sd': round(float(ym.std()), 2), 'r_gblup': r('gblup'), 'r_gca_gxe': r('gx'),
                        'r_lgb': r('lgb_s0'), 'r_main_v5': r('main_v5')})
        tabs[yr] = pd.DataFrame(rec).round(3)
    t5, t4 = tabs[2025], tabs[2024]
    summ = []
    for yr, t in ((2024, t4), (2025, t5)):
        summ.append({'year': yr, 'fields': len(t), 'rows_median': float(t['rows'].median()),
                     'both_par_seen': round(float(t['both_par_seen'].mean()), 3),
                     'yield_sd_median': round(float(t['yield_sd'].median()), 2),
                     'r_main_v5': round(float(t['r_main_v5'].mean()), 4),
                     'r_main_v5_median': round(float(t['r_main_v5'].median()), 4),
                     'fields_r_below_0.1': int((t['r_main_v5'] < 0.1).sum()),
                     'r_gblup': round(float(t['r_gblup'].mean()), 4), 'r_gca_gxe': round(float(t['r_gca_gxe'].mean()), 4),
                     'r_lgb': round(float(t['r_lgb'].mean()), 4)})
    p2 = {yr: tabs[yr]['top_P2'].value_counts().to_dict() for yr in tabs}
    rows += ['## Summary', '', pd.DataFrame(summ).to_markdown(index=False), '',
             f'Most common P2 per field: 2024 {p2[2024]}; 2025 {p2[2025]}', '',
             '## 2025 by field (sorted by r_main_v5)', '', t5.sort_values('r_main_v5').to_markdown(index=False), '',
             '## 2024 by field', '', t4.sort_values('r_main_v5').to_markdown(index=False)]
    (out / 'diag_2025.md').write_text('\n'.join(rows) + '\n', encoding='utf-8')
    log('wrote', out / 'diag_2025.md')
    # B4: hybrids at the lower clip in the main_v5 CSV
    sub = pd.read_csv(out / 'submission_main_v5.csv')
    low = sub[sub['Yield_Mg_ha'] <= 1.0 + 1e-9]
    hs = low['Hybrid'].value_counts()
    rec = []
    for h, n in hs.items():
        d = C.ph[C.ph['Hybrid'] == h]
        rec.append({'Hybrid': h, 'rows_at_clip': int(n), 'train_rows': len(d),
                    'train_years': ','.join(str(y) for y in sorted(d['Year'].unique())),
                    'train_mean_z': round(float(d['z'].mean()), 2) if len(d) else None,
                    'train_mean_yield': round(float(d['Yield_Mg_ha'].mean()), 2) if len(d) else None,
                    'seen': len(d) > 0})
    lowtab = pd.DataFrame(rec)
    hz = C.ph.groupby('Hybrid')['z'].mean()
    outl = set(hz[hz < -3].index)
    rr = []
    for scheme in ('dropyear',):
        for yr in SCHEMES[scheme]:
            P = get_parts(C, scheme, yr, ['base_arc'], [])
            P['_s'] = line_score(P, 'main_v5', cfg, 0)
            tr, _ = C.split(scheme, yr)
            o = set(tr.groupby('Hybrid')['z'].mean().pipe(lambda s: s[s < -3]).index)
            m = ~P['Hybrid'].isin(o).values
            rr.append({'scheme': scheme, 'year': yr, 'rows_mean_z_below_-3': int((~m).sum()),
                       'r_with': round(float(np.mean(list(env_rs(P, '_s').values()))), 4),
                       'r_without': round(float(np.mean(list(env_rs(P, '_s', m).values()))), 4)})
    rows = ['# Predictions at the lower clip (B4)', '', f'commit `{code_commit()}`', '',
            f'`submission_main_v5.csv`: {len(low)} rows at 1.0 Mg/ha, {len(hs)} hybrids.', '',
            lowtab.to_markdown(index=False) if len(lowtab) else '(none)', '',
            f'Training hybrids with mean z < -3 (all years): {len(outl)}', '',
            '## Validation r with and without hybrids whose training mean z < -3 (main_v5)', '',
            pd.DataFrame(rr).to_markdown(index=False)]
    if (out / 'submission_main.csv').exists():
        sm = pd.read_csv(out / 'submission_main.csv')
        g = sm.groupby('Env')['Yield_Mg_ha']
        zf = (sm['Yield_Mg_ha'] - g.transform('mean')) / g.transform('std')
        zc = zf[sm['Hybrid'].isin(hs.index)].groupby(sm['Hybrid']).mean().round(2).to_dict()
        rows += ['', '## Decision', '',
                 f'Within-field z of these hybrids in `submission_main.csv`: {zc}. Their training mean z (-1.4 to -2.4) '
                 'divided by the spread of the predictions of untested hybrids (validation r about 0.3-0.45) gives '
                 'the same order (-4 to -6), so the extreme scores match the observed yields and are kept linear: the '
                 f'score is mapped to Mg/ha with {cfg.get("score_sd", 1.0)} x the within-field SD and the floor is '
                 f'{cfg["clip_low"]} Mg/ha. `submission_main.csv`: min {sm["Yield_Mg_ha"].min():.2f} Mg/ha, '
                 f'{int((sm["Yield_Mg_ha"] <= cfg["clip_low"] + 1e-9).sum())} rows at the floor.']
    (out / 'diag_outliers.md').write_text('\n'.join(rows) + '\n', encoding='utf-8')
    log('wrote', out / 'diag_outliers.md')


# ----------------------------------------------------------------------------- seen / select

def group_rs(P, col):
    """Per field: r on all rows, on seen rows, on unseen rows (groups need >= 5 rows)."""
    rec = []
    for e, d in P.groupby('Env'):
        if len(d) < 5 or d[col].std() == 0 or d['z'].std() == 0:
            continue
        r = lambda x: float(np.corrcoef(x['z'], x[col])[0, 1]) if len(x) >= 5 and x[col].std() > 0 else np.nan
        s, u = d[d['seen']], d[~d['seen']]
        rec.append({'Env': e, 'n': len(d), 'ns': len(s), 'r': r(d), 'rs': r(s), 'ru': r(u)})
    return pd.DataFrame(rec)


def cmd_seen(a):
    """B5: weight of the observed mean for hybrids already tested, on the (c) and (d) folds."""
    C = Ctx(a.data, a.work, a.fast, a.threads)
    base = load_cfg(a.config)
    folds = [(s, y) for s in ('dropyear', 'prevyears') for y in SCHEMES[s]]
    frames = {f: get_parts(C, f[0], f[1], ['base_arc', 'site'], []) for f in folds}
    rows = []

    def score(cfg):
        out = []
        for (scheme, yr), P in frames.items():
            # B5 was chosen on the arc-kernel main (now main_arc)
            P['_s'] = line_score(P, 'main_v5' if cfg is None else 'main_arc', base if cfg is None else cfg, 0)
            g = group_rs(P, '_s')
            both = g.dropna(subset=['rs', 'ru'])
            gap = float((both['r'] - (both['rs'] * both['ns'] + both['ru'] * (both['n'] - both['ns'])) / both['n']).mean()) \
                if len(both) else np.nan
            out.append({'scheme': scheme, 'year': yr, 'seen_share': round(float(P['seen'].mean()), 3),
                        'r_all': g['r'].mean(), 'r_seen': g['rs'].mean(), 'r_unseen': g['ru'].mean(),
                        'fields_both_groups': len(both), 'gap_all_minus_groups': gap})
        return out

    # accuracy of each group under zseen/0.6, used as the 'rel' scale (pooled over folds)
    ref = pd.DataFrame(score(dict(base, seen_mode='zseen', seen_weight=0.6)))
    scale = [round(float(ref['r_seen'].mean()), 3), round(float(ref['r_unseen'].mean()), 3)]
    for mode in ('v5', 'zseen', 'rel'):
        for wb in (0.0, 0.2, 0.4, 0.6, 0.8):
            for r in score(dict(base, seen_mode=mode, seen_weight=wb, seen_scale=scale)):
                rows.append(dict(r, mode=mode, wb=wb))
    df = pd.DataFrame(rows)
    summ = df.groupby(['mode', 'wb']).agg(r_all=('r_all', 'mean'), r_seen=('r_seen', 'mean'),
                                          r_unseen=('r_unseen', 'mean'),
                                          gap=('gap_all_minus_groups', 'mean')).round(4).reset_index()
    prev = df[df['scheme'] == 'prevyears'].groupby(['mode', 'wb'])['r_all'].mean().round(4).rename('r_all_prevyears')
    summ = summ.merge(prev.reset_index(), on=['mode', 'wb'])
    txt = ['# Seen-hybrid weight (B5)', '', f'commit `{code_commit()}`; line `main` (config.json site part); folds (c) dropyear '
           '2023-2025 and (d) prevyears 2023-2025; r = mean over fields; gap = r on all rows minus the row-weighted '
           'mean of the seen-group and unseen-group r (fields where both groups have >= 5 rows).', '',
           f'`rel` scale (seen, unseen) = {scale} (group r of zseen/0.6 pooled over the folds).', '',
           '## Mean over the 6 folds', '', summ.to_markdown(index=False), '', '## By fold', '',
           df.round(4).to_markdown(index=False)]
    (Path(a.out) / 'seen_weight.md').write_text('\n'.join(txt) + '\n', encoding='utf-8')
    log('wrote', Path(a.out) / 'seen_weight.md')
    print(summ.to_string())


def d1_check(R, ref, cand, years, delta):
    """D1: gain on (a) > max(delta, 0.003), bootstrap share > 0 >= 0.90, no year below ref - delta, (b) not lower."""
    S = summarize(R)
    a, a0 = S[(cand, 0, 'a')], S[(ref, 0, 'a')]
    b, b0 = S[(cand, 0, 'b')], S[(ref, 0, 'b')]
    bs = bootstrap(pooled(R, ref, 0, 'a'), pooled(R, cand, 0, 'a'))
    gain = a['mean'] - a0['mean']
    yrs_ok = all(a[str(y)] >= a0[str(y)] - delta for y in years)
    ok = gain > max(delta, 0.003) and bs['p_pos'] >= 0.9 and yrs_ok and b['mean'] >= b0['mean']
    return {'cand': cand, 'a_mean': a['mean'], 'gain_a': round(gain, 4), 'b_mean': b['mean'],
            'gain_b': round(b['mean'] - b0['mean'], 4), 'years_a': [a[str(y)] for y in years],
            'boot_p_pos': bs['p_pos'], 'boot_90': [bs['lo90'], bs['hi90']], 'years_ok': yrs_ok, 'pass': ok}


def cmd_select(a):
    """Choose the fa / site settings on (a) and run the D1 rule for adding a site part to main."""
    C = Ctx(a.data, a.work, a.fast, a.threads)
    base = load_cfg(a.config)
    years = SCHEMES['newcross']
    frames = {y: get_parts(C, 'newcross', y, ['base_arc', 'site', 'fa', 'rn'], []) for y in years}
    # settings of the single lines: best 4-year mean on (a)
    single = {}
    cols = [c for c in frames[years[0]].columns if c.startswith(('fa_k', 'rn_', 'site_'))]
    for c in cols:
        for sk in ('a', 'b'):
            v = [np.mean(list(env_rs(P, c, subsets(P, 'newcross')[sk]).values())) for P in frames.values()]
            single[(c, sk)] = [round(float(x), 4) for x in v] + [round(float(np.mean(v)), 4)]
    best_svd = max([c for c in cols if c.startswith('fa_k')], key=lambda c: single[(c, 'a')][-1])
    best_rn = max([c for c in cols if c.startswith('rn_')], key=lambda c: single[(c, 'a')][-1])
    # plan C2: the factor-analytic SVD stays unless it is below 0.30 on (a); then the reaction norm replaces it
    best_fa = best_svd if single[(best_svd, 'a')][-1] >= 0.30 else best_rn
    best_site = max([c for c in cols if c.startswith('site_')], key=lambda c: single[(c, 'a')][-1])
    # D1 for main = main_v5 + site part
    R, seeds_seen = {}, set()
    cands = {f'{s}@{w}': dict(base, main_site=s, main_site_weight=w) for s in SITE_CFGS for w in (0.1, 0.2, 0.3, 0.4, 0.5)}
    for yr, P in frames.items():
        sub = subsets(P, 'newcross')
        for s in (0, 1, 2):
            if f'lgb_s{s}' not in P:
                continue
            seeds_seen.add((yr, s))
            P['_s'] = line_score(P, 'main_v5', base, s)
            for sk, m in sub.items():
                R[('main_v5', s, sk, yr)] = env_rs(P, '_s', m)
        for name, cfg in cands.items():
            P['_s'] = line_score(P, 'main_arc', cfg, 0)
            for sk, m in sub.items():
                R[(name, 0, sk, yr)] = env_rs(P, '_s', m)
    S = summarize(R)
    ms = [S[('main_v5', s, 'a')]['mean'] for s in (0, 1, 2) if ('main_v5', s, 'a') in S and
          all((y, s) in seeds_seen for y in years)]
    delta = round(max(ms) - min(ms), 4) if len(ms) > 1 else 0.0
    res = [d1_check(R, 'main_v5', n, years, delta) for n in cands]
    txt = ['# Settings chosen on validation (C1, C2, D1)', '', f'commit `{code_commit()}`; newcross folds 2022-2025.', '',
           '## Single lines (mean over fields; 2022, 2023, 2024, 2025, 4-year mean)', '',
           '| column | (a) both parents seen | (b) all hybrids |', '|---|---|---|']
    txt += [f'| {c} | {single[(c, "a")]} | {single[(c, "b")]} |' for c in cols]
    txt += ['', f'Chosen: fa = `{best_fa}` (best SVD `{best_svd}` {single[(best_svd, "a")][-1]}; best reaction norm `{best_rn}` '
            f'{single[(best_rn, "a")][-1]}; the SVD is kept only if >= 0.30 on (a)), site = `{best_site}` (best 4-year mean on (a)).', '',
            f'## D1: main_v5 + site part (seed spread delta of main_v5 on (a) = {delta}, seed sets {ms})', '',
            pd.DataFrame(res).to_markdown(index=False)]
    passed = [r for r in res if r['pass']]
    pick = max(passed, key=lambda r: r['gain_a'])['cand'] if passed else None
    txt += ['', f'Passing D1: {[r["cand"] for r in passed]}. Main gets: **{pick or "no site part"}**.']
    # D1 for the base of main (review 12/11): main_arc (arc blend + site) -> main on the dominance blend + site.
    # Weights stay as in config (not re-chosen).
    arc_cfg, dom_cfg = dict(base, main_base='arc'), dict(base, main_base='dom')
    R2 = {}
    for yr in years:
        P = get_parts(C, 'newcross', yr, ['base_arc', 'base_dom', 'site'], [])
        sub = subsets(P, 'newcross')
        for s in (0, 1, 2):
            for name, cfg in (('main_arc', arc_cfg), ('main_dom', dom_cfg)):
                line = 'main_arc' if name == 'main_arc' else 'main'
                if any(c not in P for c in seed_cols(line, cfg, s)):
                    continue
                P['_s'] = line_score(P, line, cfg, s)
                for sk, m in sub.items():
                    R2[(name, s, sk, yr)] = env_rs(P, '_s', m)
    S2 = summarize(R2)
    dl = {}
    for n in ('main_arc', 'main_dom'):
        v = [S2[(n, s, 'a')]['mean'] for s in (0, 1, 2) if (n, s, 'a') in S2]
        dl[n] = (round(max(v) - min(v), 4) if len(v) > 1 else 0.0, v)
    r2 = d1_check(R2, 'main_arc', 'main_dom', years, dl['main_arc'][0])
    bb = bootstrap(pooled(R2, 'main_arc', 0, 'b'), pooled(R2, 'main_dom', 0, 'b'))
    yb = [S2[('main_dom', 0, 'b')][str(y)] for y in years]
    txt += ['', '## D1: main_arc -> main with the dominance kernel blend (main_base = dom)', '',
            f'Seed spread delta on (a): main_arc {dl["main_arc"][0]} (seed sets {dl["main_arc"][1]}), '
            f'main_dom {dl["main_dom"][0]} (seed sets {dl["main_dom"][1]}). D1 uses the delta of main_arc.', '',
            pd.DataFrame([r2]).to_markdown(index=False), '',
            f'(b) by year {yb}; paired bootstrap on (b): {bb}.', '',
            f'Main base: **{"dom" if r2["pass"] else "arc"}** ({"passes" if r2["pass"] else "fails"} D1).']
    (Path(a.out) / 'select.md').write_text('\n'.join(txt) + '\n', encoding='utf-8')
    log('wrote', Path(a.out) / 'select.md', 'fa', best_fa, 'site', best_site, 'main', pick, 'delta', delta)
    log('D1 main base', json.dumps(r2), 'b', yb, json.dumps(bb))


# ----------------------------------------------------------------------------- all

def cmd_all(a):
    cmd_thin(a)
    a.lines = ','.join(cfg_lines(a))
    cmd_predict(a)
    files = [str(Path(a.out) / f'submission_{l}.csv') for l in a.lines.split(',')]
    a.files = files
    try:
        cmd_check(a)
    except SystemExit as e:
        if e.code:
            raise


def cfg_lines(a):
    return a.lines.split(',') if a.lines else ['main', 'lgb', 'fa', 'dom', 'ens', 'main_arc']


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)

    def common(p, data=True):
        if data:
            p.add_argument('--data', required=True, help='folder with Training_Data/ and Testing_Data/')
        p.add_argument('--work', default='work', help='intermediate files (thinned genotypes, cached parts)')
        p.add_argument('--out', default='out', help='outputs (CSVs, tables)')
        p.add_argument('--config', default=None, help='settings fixed by validation (default code/config.json)')
        p.add_argument('--threads', type=int, default=4)
        p.add_argument('--fast', action='store_true', help='tiny settings for the smoke test')
        p.add_argument('--refit', action='store_true', help='recompute cached parts instead of loading them')
        p.add_argument('--force', action='store_true', help='thin: rebuild the genotype matrix; with --refit: '
                       'clear a work folder built from other data and re-bind it to --data')

    p = sp.add_parser('fetch', help='download data and write the manifest')
    common(p)
    p.add_argument('--skip-download', action='store_true')
    p = sp.add_parser('thin', help='thin the 400k VCF')
    common(p)
    p.add_argument('--step', type=int, default=15)
    p.add_argument('--maf', type=float, default=0.05)
    p = sp.add_parser('cv', help='year-held-out validation')
    common(p)
    p.add_argument('--lines', default='main_v5')
    p.add_argument('--schemes', default='newcross')
    p.add_argument('--years', default='')
    p.add_argument('--seedsets', default='0', help='LightGBM seed sets (set k uses seeds 3k..3k+2)')
    p = sp.add_parser('predict', help='predict the 2026 template')
    common(p)
    p.add_argument('--lines', default='main')
    p = sp.add_parser('blend', help='S5 dry-run or S5 weights from leaderboard scores')
    common(p)
    p.add_argument('--lines', default='main,lgb,fa,dom')
    p.add_argument('--scores', default='', help='leaderboard Mean_r of the lines, comma separated')
    p = sp.add_parser('check', help='validate submission CSVs')
    common(p)
    p.add_argument('files', nargs='+')
    p = sp.add_parser('report', help='validation tables')
    common(p)
    p.add_argument('--lines', default='main_v5,main_arc,main,dom,lgb,fa,site,ens')
    p.add_argument('--pairs', default='')
    p.add_argument('--corr-lines', default='main,lgb,fa,dom,ens')
    p = sp.add_parser('compare', help='paired bootstrap between two lines')
    common(p)
    p.add_argument('a')
    p.add_argument('b')
    p.add_argument('--scheme', default='newcross')
    p.add_argument('--subset', default='a')
    p = sp.add_parser('diag', help='B3/B4 diagnostics')
    common(p)
    p = sp.add_parser('seen', help='B5 weight of the observed mean for seen hybrids')
    common(p)
    p = sp.add_parser('select', help='choose fa/site settings and run the D1 rule for main')
    common(p)
    p = sp.add_parser('stamp', help='bind an existing work folder to the data it was built from (work/data.json)')
    common(p)
    p = sp.add_parser('all', help='thin -> predict all lines -> check')
    common(p)
    p.add_argument('--lines', default='')
    p.add_argument('--step', type=int, default=15)
    p.add_argument('--maf', type=float, default=0.05)
    a = ap.parse_args()
    t0 = time.time()
    if a.cmd != 'fetch':
        guard_work(a)
    {'fetch': cmd_fetch, 'thin': cmd_thin, 'cv': cmd_cv, 'predict': cmd_predict, 'blend': cmd_blend,
     'check': cmd_check, 'report': cmd_report, 'compare': cmd_compare, 'diag': cmd_diag, 'seen': cmd_seen,
     'select': cmd_select, 'stamp': cmd_stamp, 'all': cmd_all}[a.cmd](a)
    log(f'{a.cmd} done in {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()

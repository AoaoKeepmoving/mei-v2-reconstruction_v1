# -*- coding: utf-8 -*-
"""
MEI.v2 指数重建（最终版，对应 AOS-2026-08-0280 R2 稿件）
========================================================
本脚本一次跑完，从 JRA-3Q 五要素场重建 MEI.v2 型指数，并输出与 NOAA PSL
官方产品的逐项一致性指标。与稿件 Section 2.2 / Algorithm 1 完全对应。

流程
----
1. 权重表：用 JRA-3Q SST 的陆地掩膜（陆地为 NaN）在 2°x2° 格上统计海洋占比；
   只保留太平洋扇区（排除墨西哥湾与加勒比海，即 MEI 域内的大西洋水域）。
2. 逐变量预处理：
   (a) 取 30°S–30°N, 100°E–290°E，经纬度转换，剔除非海格点；
   (b) 相对 1980–2018 月气候态求异常，并按格点除以时间标准差；
   (c) 乘海洋占比权重（Pacific only）；
   (d) 乘 sqrt(cos φ) —— 因为 (b) 已把方差归一化，乘平方根才使格点方差
       正比于 cos φ，从而得到面积加权（Baldwin et al. 2009）；
   (e) 两个月滑动平均（"以该月结尾的双月平均场"）。
3. 12 个重叠双月季节分别做 EOF：
   目标月 m 使用以 m 结尾的双月窗口（DJ 对应 1 月、JF 对应 2 月 … ND 对应 12 月），
   每季单独一次精确 SVD，季节内标准化，逐季用赤道东太平洋 SST 异常定符号，
   最后拼接并整体标准化。
4. 指标：Pearson r、Spearman、R²、RMSE、MAE、MBE、振幅比、回归斜率、macro-F1，
   均附移动块自助法 95% 置信区间。

与稿件数值的对应（552 个月，1979-01 至 2024-12）：
    r = 0.9922, R² = 0.9845, RMSE = 0.1423, MBE = +0.0651,
    amplitude ratio = 1.0288, slope = 0.9644, macro-F1 = 0.9308

用法
----
    python MEI_v2_final.py

输入（路径见下方 CONFIG 区）
    JRA-3Q 月平均：SST / SLP / U10 / V10 / OLR
    NOAA PSL 的 MEI.v2 序列（仅用于验证与展示，不参与重建）

输出（默认写到脚本所在目录）
    ocean_fraction_pacific.csv     2° 海洋占比权重表（Pacific only）
    mei_v2_reconstructed.txt       重建序列（552 行，1979-01 起逐月）
    mei_v2_metrics.txt             九项指标与 95% 置信区间
    mei_v2_vs_noaa.png             重建序列与官方产品的对照图
"""
import os

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# ---------------------------------------------------------------- CONFIG
_HERE = os.path.dirname(os.path.abspath(__file__))

SST = r'F:/guance_data/JRA-3Q/combined_sst.nc'
MSL = r'F:/guance_data/JRA-3Q/combined_msl.nc'
U10 = r'F:/guance_data/JRA-3Q/combined_u10.nc'
V10 = r'F:/guance_data/JRA-3Q/combined_v10.nc'
OLR = r'F:/guance_data/JRA-3Q/olr-monthly_197901_202505.nc'
MEI_REF = r'D:/experience_date/MEI.v2_Noaa_197901-202412.txt'

OUTDIR = _HERE                      # 输出目录
WEIGHT_CSV = os.path.join(_HERE, 'ocean_fraction_pacific.csv')

LAT_MIN, LAT_MAX = -30, 30          # 目标域：30°S–30°N
LON_MIN, LON_MAX = 100, 290         # 100°E–70°W（0–360 约定）
BASE = ('1980-01-01', '2018-12-31')  # 气候态参考期，与 NOAA PSL 一致
SMOOTH = 2                          # 双月滑动窗口
LAT_WEIGHT = 'sqrtcos'              # sqrt(cos φ)；'cos' 或 'none' 可切换
PERIOD = ('1979-01', '2024-12')     # 论文研究期

# MEI 域内的大西洋水域（墨西哥湾 / 加勒比海 / 西部大西洋），权重置 0
ATLANTIC_BOXES = [((262, 286), (21, 31)),     # Gulf of Mexico / Florida Strait
                  ((279, 290), (9, 31))]      # Caribbean Sea + western Atlantic (9°N 以北)

CI_LEVEL, N_BOOT, BLOCK, THR = 95, 1000, 12, 0.5

LATNAME = {'sst': 'wtmp-sfc-fc-ll125-mn', 'msl': 'prmsl-msl-an-ll125-mn',
           'u10': 'ugrd10m-hgt-an-ll125-mn', 'v10': 'vgrd10m-hgt-an-ll125-mn',
           'olr': 'olr'}
VARIABLES = ['sst', 'msl', 'olr', 'u10', 'v10']
FILES = {'sst': SST, 'msl': MSL, 'u10': U10, 'v10': V10, 'olr': OLR}


def build_ocean_fraction(path=WEIGHT_CSV, step=2, n_times=6):
    ds = xr.open_dataset(SST).rename({LATNAME['sst']: 'sst'})
    ocean = np.zeros(ds['sst'].shape[1:], dtype=bool)
    idx = np.linspace(0, ds.sizes['time'] - 1, n_times).astype(int)
    for t in idx:
        ocean |= ~np.isnan(ds['sst'].isel(time=t).values)
    lat, lon = ds.lat.values, ds.lon.values
    ds.close()

    atl = np.zeros_like(ocean)
    for (lo0, lo1), (la0, la1) in ATLANTIC_BOXES:
        atl |= ((lat[:, None] >= la0) & (lat[:, None] <= la1) &
                (lon[None, :] >= lo0) & (lon[None, :] <= lo1))
    usable = ocean & ~atl

    rows = []
    for la0 in np.arange(-30, 30, step):
        ila = (lat >= la0) & (lat < la0 + step)
        for lo0 in np.arange(0, 360, step):
            if lo0 < LON_MIN or lo0 >= LON_MAX:
                rows.append(dict(lon_min=lo0, lon_max=lo0 + step, lat_min=la0,
                                 lat_max=la0 + step, ocean_percent=0.0))
                continue
            ilo = (lon >= lo0) & (lon < lo0 + step)
            sub = usable[np.ix_(ila, ilo)]
            pct = 100.0 * sub.mean() if sub.size else 0.0
            rows.append(dict(lon_min=lo0, lon_max=lo0 + step, lat_min=la0,
                             lat_max=la0 + step, ocean_percent=round(float(pct), 2)))
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    print('  ocean-fraction table -> {}  ({} rows, mean {:.1f}%)'
          .format(path, len(df), df.ocean_percent.mean()))
    return df


def weight_lookup(df):
    table = {(r.lon_min, r.lon_max, r.lat_min, r.lat_max): r.ocean_percent
             for _, r in df.iterrows()}

    def get_weight(lon_val, lat_val):
        lv = lon_val % 360
        for (lo0, lo1, la0, la1), pct in table.items():
            a, b = lo0 % 360, lo1 % 360
            inside = (lv >= a) or (lv <= b) if a > b else (a <= lv <= b)
            if inside and (la0 <= lat_val <= la1):
                return pct / 100.0
        return np.nan
    return get_weight


def load_variables():
    out = {}
    for var in ('sst', 'msl', 'u10', 'v10'):
        ds = xr.open_dataset(FILES[var]).rename({LATNAME[var]: var})
        ds = ds.sel(time=slice('1979-01-01', '2025-06-01'))
        out[var] = ds
    olr = xr.open_dataset(FILES['olr']).resample(time='MS').mean()
    out['olr'] = olr.sel(time=slice('1979-01-01', '2025-06-01'))
    return out


def build_matrix(weight_df, lat_weight=LAT_WEIGHT, smooth=SMOOTH, base=BASE, verbose=True):
    raw = load_variables()
    get_weight = weight_lookup(weight_df)
    vweight = np.vectorize(get_weight)
    combined, n34_series = [], None

    for var in VARIABLES:
        ds = raw[var].copy(deep=True)
        mask = ((ds.lat >= LAT_MIN) & (ds.lat <= LAT_MAX) &
                (ds.lon >= LON_MIN) & (ds.lon <= LON_MAX))
        ds = ds.where(mask.compute(), drop=True)
        ds['lon'] = (ds.lon + 180) % 360 - 180
        lon2d, lat2d = np.meshgrid(ds.lon.values, ds.lat.values)
        ds = ds.where(~np.isnan(ds.isel(time=0)))

        clim = ds.sel(time=slice(*base)).groupby('time.month').mean('time')
        anom = ds.groupby('time.month').map(lambda d: d - clim.sel(month=d['time.month']))
        anom = anom / anom.std(dim='time', keep_attrs=True)

        w = xr.DataArray(vweight(lon2d, lat2d), dims=['lat', 'lon'],
                         coords={'lat': ds.lat, 'lon': ds.lon}, name='weight')
        anom[var] = anom[var] * w.expand_dims(time=anom.time)

        anom = anom.dropna(dim='lat', how='all').dropna(dim='lon', how='all')
        anom['lon'] = (anom.lon + 360) % 360
        anom = anom.sortby('lon')

        latr = np.deg2rad(anom['lat'])
        lw = {'cos': np.cos(latr), 'sqrtcos': np.sqrt(np.cos(latr)),
              'none': xr.ones_like(latr)}[lat_weight]
        anom[var] = anom[var] * lw

        sm = anom.rolling(time=smooth, min_periods=1).mean() if smooth > 1 else anom

        if var == 'sst':
            box = ((anom.lat >= -5) & (anom.lat <= 5) &
                   (anom.lon >= 190) & (anom.lon <= 240))
            n34_series = sm['sst'].where(box).mean(dim=['lat', 'lon']).to_series()

        vd = sm[var].stack(ncol=['lat', 'lon']).transpose('time', 'ncol')
        combined.append(vd.expand_dims(variable=[var]))

    ds_all = xr.concat(combined, dim='variable', join='inner')
    stacked = (ds_all.unstack('ncol')
                     .stack(feature=('variable', 'lat', 'lon'))
                     .transpose('time', 'feature'))
    tidx = stacked.indexes['time']
    time = pd.to_datetime(tidx.to_datetimeindex()
                          if hasattr(tidx, 'to_datetimeindex') else stacked.time.values)
    months = np.asarray(time.month)
    n34 = n34_series.reindex(time).values

    filled = SimpleImputer(strategy='constant', fill_value=0).fit_transform(stacked.values)
    if verbose:
        print('  design matrix {}  {}~{}  (lat weight = {}, smooth = {})'
              .format(filled.shape, time[0].strftime('%Y-%m'),
                      time[-1].strftime('%Y-%m'), lat_weight, smooth))
    return filled, time, months, n34


def season_bounds(m):
    return (12 if m == 1 else m - 1, m)

def seasonal_eof(filled, months, n34, verbose=True):
    n = len(filled)
    out = np.full(n, np.nan)
    info = []
    for m in range(1, 13):
        m1, m2 = season_bounds(m)
        sel = months == m
        pca = PCA(n_components=1, svd_solver='full')
        z = pca.fit_transform(filled[sel])[:, 0]
        z = (z - z.mean()) / z.std()
        ref = n34[sel]
        ok = ~np.isnan(ref)
        corr = float(np.corrcoef(z[ok], ref[ok])[0, 1])
        if corr < 0:
            z = -z
        out[sel] = z
        info.append((m, m1, m2, int(sel.sum()),
                     float(pca.explained_variance_ratio_[0]), corr))
    assert not np.isnan(out).any(), '存在未填充的月份'
    if verbose:
        print('  season  n   EVR(%)')
        for m, m1, m2, k, evr, _ in info:
            print('    {:02d}-{:02d}  {:3d}  {:6.2f}'.format(m1, m2, k, evr * 100))
        print('  mean PC1 variance explained: {:.2f}%'
              .format(np.mean([x[4] for x in info]) * 100))
    return (out - out.mean()) / out.std()


def classify(x, thr=THR):
    return np.where(x >= thr, 1, np.where(x <= -thr, -1, 0))


def macro_f1(pred, ref, thr=THR):
    cp, cr = classify(pred, thr), classify(ref, thr)
    f1s = []
    for lab in (-1, 0, 1):
        tp = np.sum((cp == lab) & (cr == lab))
        fp = np.sum((cp == lab) & (cr != lab))
        fn = np.sum((cp != lab) & (cr == lab))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return float(np.mean(f1s))


def all_metrics(a, b):
    lr = stats.linregress(a, b)
    return {
        'pearson_r': float(np.corrcoef(a, b)[0, 1]),
        'spearman_r': float(stats.spearmanr(a, b).correlation),
        'R2': float(lr.rvalue ** 2),
        'RMSE': float(np.sqrt(np.mean((a - b) ** 2))),
        'MAE': float(np.mean(np.abs(a - b))),
        'MBE': float(np.mean(a - b)),
        'amp_ratio': float(np.std(a) / np.std(b)),
        'slope': float(lr.slope),
        'macro_F1': macro_f1(a, b),
    }


FUNCS = {
    'pearson_r': lambda x, y: float(np.corrcoef(x, y)[0, 1]),
    'spearman_r': lambda x, y: float(stats.spearmanr(x, y).correlation),
    'R2': lambda x, y: float(stats.linregress(x, y).rvalue ** 2),
    'RMSE': lambda x, y: float(np.sqrt(np.mean((x - y) ** 2))),
    'MAE': lambda x, y: float(np.mean(np.abs(x - y))),
    'MBE': lambda x, y: float(np.mean(x - y)),
    'amp_ratio': lambda x, y: float(np.std(x) / np.std(y)),
    'slope': lambda x, y: float(stats.linregress(x, y).slope),
    'macro_F1': macro_f1,
}


def block_bootstrap_ci(a, b, func, B=N_BOOT, L=BLOCK, seed=42):
    rng = np.random.default_rng(seed)
    n = len(a)
    nb = int(np.ceil(n / L))
    vals = []
    for _ in range(B):
        starts = rng.integers(0, n - L + 1, nb)
        idx = np.concatenate([np.arange(s, s + L) for s in starts])[:n]
        try:
            vals.append(func(a[idx], b[idx]))
        except Exception:
            vals.append(np.nan)
    v = np.asarray(vals, float)
    lo, hi = np.nanpercentile(v, [(100 - CI_LEVEL) / 2, 100 - (100 - CI_LEVEL) / 2])
    return float(lo), float(hi)


def main():
    print('[1/4] ocean-fraction weight table')
    wdf = build_ocean_fraction()

    print('[2/4] preprocessing (5 variables -> design matrix)')
    filled, time, months, n34 = build_matrix(wdf)

    print('[3/4] 12 overlapping two-month seasons, EOF per season')
    mei = seasonal_eof(filled, months, n34)
    s = pd.Series(mei, index=time, name='mei_calc')
    ref = np.loadtxt(MEI_REF, dtype=np.float32).reshape(-1)
    ref_s = pd.Series(ref, index=pd.date_range('1979-01-01', periods=len(ref), freq='MS'),
                      name='mei_noaa')
    df = pd.concat([s, ref_s], axis=1, join='inner').loc[PERIOD[0]:PERIOD[1]].dropna()
    a, b = df['mei_calc'].values, df['mei_noaa'].values
    if np.corrcoef(a, b)[0, 1] < 0:      # 全局符号兜底
        a = -a
        print('  [note] global sign flipped to match the reference product')
    print('  aligned: {} months, {}~{}'.format(len(a), df.index[0].strftime('%Y-%m'),
                                               df.index[-1].strftime('%Y-%m')))

    print('[4/4] metrics + moving-block bootstrap CI')
    m = all_metrics(a, b)
    lines = ['MEI.v2 reconstruction vs NOAA PSL operational product',
             'period: {} ~ {}  (n={})'.format(df.index[0].strftime('%Y-%m'),
                                              df.index[-1].strftime('%Y-%m'), len(a)),
             'config: 12-season EOF, base 1980-2018, ocean weight = Pacific sector only, '
             'latitude weight = sqrt(cos), 2-month smoothing',
             'CI: moving-block bootstrap, B={}, block={} months, {}%'.format(N_BOOT, BLOCK, CI_LEVEL),
             '', '{:<12}{:>10}{:>10}{:>10}'.format('metric', 'value', 'ci_low', 'ci_high')]
    print()
    print('{:<12}{:>10}{:>22}'.format('metric', 'value', '95% CI'))
    for k, f in FUNCS.items():
        lo, hi = block_bootstrap_ci(a, b, f)
        lines.append('{:<12}{:>10.4f}{:>10.4f}{:>10.4f}'.format(k, m[k], lo, hi))
        print('{:<12}{:>10.4f}{:>22}'.format(k, m[k], '[{:+.4f}, {:+.4f}]'.format(lo, hi)))
    roll = pd.Series(a, index=df.index).rolling(120).corr(pd.Series(b, index=df.index))
    monthly = {mo: float(np.corrcoef(a[df.index.month == mo], b[df.index.month == mo])[0, 1])
               for mo in range(1, 13)}
    lines += ['', 'running r (10-yr): min={:.4f} max={:.4f}'.format(roll.min(), roll.max()),
              'monthly r: ' + ', '.join('{}:{:.4f}'.format(k, v) for k, v in monthly.items())]
    print('\n  10-yr running r: {:.4f} - {:.4f}'.format(roll.min(), roll.max()))
    print('  monthly r: ' + '  '.join('{}:{:.3f}'.format(k, v) for k, v in monthly.items()))

    np.savetxt(os.path.join(OUTDIR, 'mei_v2_reconstructed.txt'), a, fmt='%.7f')
    with open(os.path.join(OUTDIR, 'mei_v2_metrics.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')

    plt.rcParams.update({'font.family': 'Times New Roman', 'mathtext.fontset': 'stix',
                         'axes.unicode_minus': False})
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(df.index, b, color='black', lw=1.8, label='MEI.v2_Publish')
    ax.plot(df.index, a, color='#d62728', lw=1.0, label='MEI.v2_Calculate')
    ax.axhline(0, color='gray', lw=0.5, ls=':')
    ax.set_xlim(df.index[0], df.index[-1])
    ax.set_xlabel('Year', fontweight='bold')
    ax.set_ylabel('MEI.v2 Index', fontweight='bold')
    ax.legend(loc='upper left', frameon=False, fontsize=9, ncol=2)
    ax.text(0.99, 0.95, 'r = {:.3f}   RMSE = {:.3f}'.format(m['pearson_r'], m['RMSE']),
            transform=ax.transAxes, ha='right', va='top', fontsize=9)
    ax.xaxis.set_major_locator(mdates.YearLocator(5))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
    fig.tight_layout()
    fig.savefig(os.path.join(OUTDIR, 'mei_v2_vs_noaa.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)

    print('\noutputs written to {}'.format(OUTDIR))
    print('  ocean_fraction_pacific.csv / mei_v2_reconstructed.txt / '
          'mei_v2_metrics.txt / mei_v2_vs_noaa.png')
    return m


if __name__ == '__main__':
    main()

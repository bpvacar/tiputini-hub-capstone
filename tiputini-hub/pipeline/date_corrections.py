"""Capture-date corrections for the camera trap photos that go into the labeler.

Nothing is written to the photos. For every photo whose EXIF date cannot be right,
this produces an interval [corrected_min, corrected_max], the method and the evidence.

Rules, each checked against the photos themselves (see the wiki, Inventario Dropbox TBS):
  * TBS monitoring: the EXIF must fall inside the deployment logged in
    "Inventario, Sitios de estudio y Metadatos.xlsx" (sheet "Metadatos y problemas").
    Browning BTC5HDPY cameras that lose the clock write EXIF 1970-01-01 and print
    01/01/2019 12:00AM, so no time survives; EK113 cameras restart in 2012 or 2014.
  * Files are numbered in shooting order, so a photo with a bad date lies between the
    previous and the next photo of the same folder that has a good one. Without such
    neighbours, the deployment (install, uninstall) bounds it.
  * Blake's Bushnell at M4200/B-7 (2026 season) prints 2293: the folder says Jan-Mar 2026.
  * SBP card E4.9 (folder 2024.05-06) has the clock in July 2007; the folder is the
    approximate capture period according to the card README.
  * Synology thumbnails (@eaDir) are not photos and are excluded.

usage: date_corrections.py <photos.parquet> <metadata.xlsx> <out_dir>
  photos.parquet: columns path (NFC, starting with /INVESTIGACIÓN TBS/...) and exif
"""
import re
import sys
from pathlib import Path

import openpyxl
import pandas as pd

MON = 'Respaldos por meses/'
TOL_BEFORE, TOL_AFTER = pd.Timedelta(days=1), pd.Timedelta(days=2)


def deployments(xlsx):
    ws = openpyxl.load_workbook(xlsx, read_only=True, data_only=True)['Metadatos y problemas']
    rows = list(ws.iter_rows(values_only=True))
    cols = ['site', 'cfg', 'cam', 'install', 'inst_by', 'uninstall', 'un_by', 'notes',
            'days', 'nfiles', 'fmt', 'link', 'problems', 'img_problem']
    d = pd.DataFrame([r[:14] for r in rows[1:]], columns=cols)
    d = d[d.install.notna() & d.uninstall.notna()].copy()
    d['install'] = pd.to_datetime(d.install)
    d['uninstall'] = pd.to_datetime(d.uninstall)
    return d


def folder_span(folder):
    """'2025.11.13' -> that day; '2025.07' -> the month; '2026.01-03' -> Jan to Mar."""
    n = [int(x) for x in re.findall(r'\d+', folder)]
    if re.fullmatch(r'\d{4}\.\d{2}-\d{2}.*', folder):
        a = pd.Timestamp(n[0], n[1], 1)
        return a, pd.Timestamp(n[0], n[2], 1) + pd.offsets.MonthEnd(0)
    if len(n) >= 3:
        a = pd.Timestamp(n[0], n[1], n[2])
        return a, a
    a = pd.Timestamp(n[0], n[1], 1)
    return a, a + pd.offsets.MonthEnd(0)


def deployment_for(dep, station, folder):
    a, b = folder_span(folder)
    c = dep[(dep.site == station) & (dep.uninstall >= a - pd.Timedelta(days=3))
            & (dep.uninstall <= b + pd.Timedelta(days=3))]
    if (c.cfg == 'F').any():
        c = c[c.cfg == 'F']
    if c.empty:
        return None
    return c.install.min(), c.uninstall.max(), '; '.join(str(x) for x in c.problems.dropna().unique())


def main(photos, xlsx, out_dir):
    p = pd.read_parquet(photos)
    dep = deployments(xlsx)
    p['dir'] = p.path.str.rsplit('/', n=1).str[0]
    p['name'] = p.path.str.rsplit('/', n=1).str[1]
    p['bad'] = False
    p['problem'] = ''
    p['lo'] = pd.NaT
    p['hi'] = pd.NaT
    p['evidence'] = ''

    excluded = p[p.path.str.contains('/@eaDir/')]
    p = p.drop(excluded.index)

    # Monitoring: EXIF against the logged deployment.
    mon = p.path.str.contains(MON) & ~p.path.str.contains('John Blake')
    p.loc[mon, 'folder'] = p.loc[mon, 'path'].str.extract(MON + r'([^/]+)/')[0]
    p.loc[mon, 'station'] = p.loc[mon, 'path'].str.extract(r'/((?:H|M|P)\d{3,4})[A-Z]?/')[0]
    for (folder, station), g in p[mon & p.station.notna()].groupby(['folder', 'station']):
        d = deployment_for(dep, station, folder)
        if d is None:
            continue
        i, u, probs = d
        out = ~((g.exif >= i - TOL_BEFORE) & (g.exif <= u + TOL_AFTER))
        idx = g.index[out]
        p.loc[g.index, 'lo'] = i
        p.loc[g.index, 'hi'] = u + pd.Timedelta(hours=23, minutes=59)
        p.loc[g.index, 'evidence'] = f'deployment {station} {i.date()} to {u.date()} (log: {probs or "no problem noted"})'
        p.loc[idx, 'bad'] = True
        p.loc[idx, 'problem'] = 'EXIF outside the logged deployment'
        p.loc[idx.intersection(g.index[g.exif.dt.year == 1970]), 'problem'] = 'clock lost (EXIF 1970, imprint 01/01/2019 12:00AM)'

    # Only the photos whose EXIF falls outside the folder's period: the same card can hold
    # photos taken before the clock failed.
    blake = (p.path.str.contains('2026.01-03 John Blake/Pictures 2026/M4200/B-7/')
             & ~p.exif.between(pd.Timestamp('2026-01-01'), pd.Timestamp('2026-03-31 23:59')))
    p.loc[blake, ['bad', 'problem', 'lo', 'hi', 'evidence']] = [
        True, 'clock broken (EXIF and imprint 2293-12-22)', pd.Timestamp('2026-01-01'),
        pd.Timestamp('2026-03-31 23:59'), 'folder 2026.01-03 = January to March 2026']

    sbp = (p.path.str.contains('/SBP Cámaras Trampa/2024.05-06/E4.9/')
           & ~p.exif.between(pd.Timestamp('2024-05-01'), pd.Timestamp('2024-06-30 23:59')))
    p.loc[sbp, ['bad', 'problem', 'lo', 'hi', 'evidence']] = [
        True, 'clock reset (EXIF and imprint July 2007, running)', pd.Timestamp('2024-05-01'),
        pd.Timestamp('2024-06-30 23:59'), 'folder 2024.05-06 = approximate capture period (card README)']

    # Photos without any EXIF date (unreadable header): only their neighbours bound them.
    noexif = p.exif.isna() & ~p.bad
    p.loc[noexif, ['bad', 'problem', 'evidence']] = [True, 'no EXIF date', 'no EXIF date']

    # Narrow every bad photo with the good neighbours of its own folder (shooting order).
    p['seq'] = p.name.str.extract(r'(\d+)')[0].astype(float)
    for d, g in p[p.dir.isin(p.loc[p.bad, 'dir'].unique())].groupby('dir'):
        g = g.sort_values(['seq', 'name'])
        good = g[~g.bad & g.exif.notna()]
        for ix in g.index[g.bad]:
            s = g.loc[ix, 'seq']
            before = good[good.seq < s].exif
            after = good[good.seq > s].exif
            # A camera that jumps back in time somewhere else in the folder does not matter;
            # these two neighbours must be in order between themselves.
            if len(before) and len(after) and before.iloc[-1] > after.iloc[0]:
                p.loc[ix, 'evidence'] += '; neighbours out of order, not used'
                continue
            lo, hi = p.loc[ix, 'lo'], p.loc[ix, 'hi']
            if len(before) and (pd.isna(lo) or before.iloc[-1] > lo):
                lo = before.iloc[-1]
                p.loc[ix, 'evidence'] += f'; after {good.loc[before.index[-1], "name"]}'
            if len(after) and (pd.isna(hi) or after.iloc[0] < hi):
                hi = after.iloc[0]
                p.loc[ix, 'evidence'] += f'; before {good.loc[after.index[0], "name"]}'
            p.loc[ix, ['lo', 'hi']] = [lo, hi]

    bad = p[p.bad].copy()
    bad['days'] = (bad.hi - bad.lo).dt.total_seconds() / 86400
    assert bad.lo.notna().all() and bad.hi.notna().all(), 'a bad date was left without bounds'
    assert (bad.lo <= bad.hi).all(), 'an inverted interval: neighbours or deployment contradict each other'
    out = Path(out_dir)
    bad.assign(path='/NAS' + bad.path, exif=bad.exif.astype(str))[
        ['path', 'exif', 'problem', 'lo', 'hi', 'days', 'evidence']
    ].rename(columns={'lo': 'corrected_min', 'hi': 'corrected_max', 'days': 'interval_days'}
             ).sort_values('path').to_csv(out / 'date_corrections.csv', index=False)
    ('/NAS' + excluded.path).to_frame('path').assign(reason='Synology thumbnail (@eaDir), not a photo').to_csv(
        out / 'excluded_files.csv', index=False)
    print(f'bad dates: {len(bad)}  excluded: {len(excluded)}')
    print(bad.groupby('problem').days.describe()[['count', '50%', 'max']].round(1).to_string())


if __name__ == '__main__':
    main(*sys.argv[1:4])

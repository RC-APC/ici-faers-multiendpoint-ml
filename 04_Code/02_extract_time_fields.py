# -*- coding: utf-8 -*-
"""Independent lookup of report time fields from the openFDA drug-event endpoint."""
import os, json, time, calendar, urllib.request, urllib.parse, datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

API = 'https://api.fda.gov/drug/event.json'
ICI = ['nivolumab', 'pembrolizumab', 'atezolizumab', 'ipilimumab', 'durvalumab',
       'avelumab', 'cemiplimab', 'tremelimumab']
ICI_S = 'patient.drug.medicinalproduct:(%s)' % ' OR '.join(ICI)

PKG = os.environ.get('FAERS_ML_DIR', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK = os.environ.get('FAERS_TIME_WORK_DIR', os.path.join(PKG, '07_Analytic_Data'))
OUT = os.path.join(WORK, 'report_time_fields.jsonl')
AUDIT = os.path.join(WORK, 'report_time_fields_audit.json')
IDS_FILE = os.environ.get('FAERS_IDS_FILE', os.path.join(WORK, 'case_ids.json'))
RAW = os.path.join(WORK, 'monthly_raw.jsonl')  # append-only progress log
DONE = os.path.join(WORK, 'done_months.json')


def fetch(search, skip=0, limit=500, fails=None):
    url = '%s?search=%s&limit=%d&skip=%d' % (API, urllib.parse.quote(search), limit, skip)
    for i in range(10):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=90) as r:
                return json.loads(r.read().decode())
        except Exception as e:
            if fails is not None:
                fails[0] += 1
            if '404' in str(e):
                return {'results': [], 'meta': {'results': {'total': 0}}}
            time.sleep(2 * (i + 1))
    raise RuntimeError('fetch failed after retries: %s skip=%d' % (search[:60], skip))


def parse_date(s):
    s = str(s or '').strip()
    if not s.isdigit():
        return None
    try:
        if len(s) == 8: return datetime.date(int(s[:4]), int(s[4:6]), int(s[6:8]))
        if len(s) == 6: return datetime.date(int(s[:4]), int(s[4:6]), 1)
        if len(s) == 4: return datetime.date(int(s), 1, 1)
    except ValueError:
        return None
    return None


def slim_time(r):
    p = r.get('patient', {})
    recv = str(r.get('receivedate') or '')
    ici_starts, any_starts = [], []
    n_start = 0
    for dr in p.get('drug', []):
        ds = dr.get('drugstartdate')
        if not ds: continue
        mn = str(dr.get('medicinalproduct', '')).lower()
        if any(x in mn for x in ICI):
            ici_starts.append((str(ds), str(dr.get('drugstartdateformat', ''))))
            n_start += 1
        any_starts.append(str(ds))
    out = {'id': str(r.get('safetyreportid')), 'recv': recv,
           'ici_start': '', 'ici_fmt': '', 'any_start': '',
           'ttr_days': None, 'n_start': n_start}
    if ici_starts:
        def key(t):
            d = parse_date(t[0])
            return (d or datetime.date(9999, 12, 31), t[0])
        ds, fmt = min(ici_starts, key=key)
        out['ici_start'], out['ici_fmt'] = ds, fmt
        rd, sd = parse_date(recv), parse_date(ds)
        if rd and sd:
            out['ttr_days'] = (rd - sd).days
    if any_starts:
        def key2(s):
            d = parse_date(s)
            return (d or datetime.date(9999, 12, 31), s)
        out['any_start'] = min(any_starts, key=key2)
    return out


def fetch_month(y, m):
    lo = '%04d%02d01' % (y, m)
    hi = '%04d%02d%02d' % (y, m, calendar.monthrange(y, m)[1])
    s = '%s AND receivedate:[%s TO %s]' % (ICI_S, lo, hi)
    fails = [0]
    first = fetch(s, 0, 500, fails)
    n = first.get('meta', {}).get('results', {}).get('total', 0)
    recs = list(first.get('results', []))
    skip = 500
    while skip < n:
        more = fetch(s, skip, 500, fails)
        page = more.get('results', [])
        if not page: raise RuntimeError('short page %s skip=%d' % (lo[:6], skip))
        recs.extend(page); skip += 500
    if len(recs) < n: raise RuntimeError('incomplete %s %d/%d' % (lo[:6], len(recs), n))
    return lo[:6], [slim_time(r) for r in recs], n, fails[0]


def main():
    os.makedirs(WORK, exist_ok=True)
    target_ids = set(json.load(open(IDS_FILE)))
    print('target ids', len(target_ids), flush=True)

    done = set(json.load(open(DONE))) if os.path.exists(DONE) else set()
    print('months already done', len(done), flush=True)

    months = [(y, m) for y in range(2019, 2027) for m in range(1, 13)
              if not (y == 2026 and m > 9)]
    todo = [(y, m) for y, m in months if '%04d%02d' % (y, m) not in done]
    print('months todo', len(todo), flush=True)

    # append rows to RAW as months complete
    raw_f = open(RAW, 'a', encoding='utf-8')
    month_audit = []
    # writes happen only in this main thread (as_completed loop), so no file lock needed
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(fetch_month, y, m): (y, m) for y, m in todo}
        for fut in as_completed(futs):
            ym, (label, rows, n, fails) = futs[fut], fut.result()
            for o in rows:
                raw_f.write(json.dumps(o, ensure_ascii=False) + '\n')
            raw_f.flush()
            done.add(label)
            json.dump(sorted(done), open(DONE, 'w'), )
            month_audit.append({'month': label, 'total': n, 'pulled': len(rows), 'failures': fails})
            print('done', label, 'n', n, 'done_count', len(done), flush=True)
    raw_f.close()

    # merge by id, keep only target ids
    best = {}
    for line in open(RAW, encoding='utf-8'):
        try: o = json.loads(line)
        except: continue
        rid = o['id']
        if rid not in target_ids: continue
        # prefer row with ici_start if any
        if rid not in best or (o.get('ici_start') and not best[rid].get('ici_start')):
            best[rid] = o
    tmp = OUT + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        for rid, o in best.items():
            f.write(json.dumps(o, ensure_ascii=False) + '\n')
    os.replace(tmp, OUT)

    cov = sum(1 for o in best.values() if o.get('ici_start'))
    audit = {'records': len(best), 'target_ids': len(target_ids),
             'matched': len(best), 'missing_from_api': len(target_ids - set(best)),
             'with_ici_start': cov,
             'coverage_pct': round(100.0 * cov / len(best), 2) if best else 0,
             'months': month_audit}
    json.dump(audit, open(AUDIT, 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
    print('DONE rows=%d ici_start=%d (%.1f%%)' % (len(best), cov, audit['coverage_pct']), flush=True)


if __name__ == '__main__':
    main()

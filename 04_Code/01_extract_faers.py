# -*- coding: utf-8 -*-
"""Monthly openFDA drug-event extraction with resumable merge, fail-loud fetch and per-month completeness checks."""
import os
import json
import time
import calendar
import urllib.request
import urllib.parse

# --- R9 path configuration (override via env vars) ---
BASE_DIR = os.environ.get(
    'FAERS_ML_DIR',
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
)
WORK_DIR = os.environ.get('FAERS_WORK_DIR', os.path.dirname(os.path.abspath(__file__)))
# P0-2: the single source of truth for the extracted-cases path.
CASES = os.environ.get('FAERS_CASES_JSONL', os.path.join(WORK_DIR, 'faers_ici_reports.jsonl'))
AUDIT = os.environ.get('FAERS_EXTRACTION_AUDIT', os.path.join(WORK_DIR, 'extraction_audit.json'))
# Legacy backup filename(s) still honoured as resume sources if present.
BACKUP_NAMES = ('v6_ici_cases_partial_backup.jsonl',)

API = 'https://api.fda.gov/drug/event.json'
ICI = ['nivolumab', 'pembrolizumab', 'atezolizumab', 'ipilimumab', 'durvalumab',
       'avelumab', 'cemiplimab', 'tremelimumab']
ICI_S = 'patient.drug.medicinalproduct:(%s)' % ' OR '.join(ICI)


def fetch(search, skip=0, limit=500, fails=None):
    """Fetch one page; raise on exhausted retries instead of returning total=0."""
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
    raise RuntimeError('OpenFDA fetch failed after 10 retries: %s, skip=%d' % (search[:80], skip))


def _age_years(raw, unit):
    """Convert openFDA patientonsetage to years.

    Unit codes: 800=day, 801=year, 802=month, 803=decade, 804=week,
    805=hour, 806=minute. Returns None when missing, unparseable or
    biologically implausible (>120 y or <=0 y after conversion).
    """
    if raw in (None, '') or str(raw).strip() == '':
        return None
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return None
    fac = {800: 1/365.0, 801: 1.0, 802: 1/12.0, 803: 10.0,
           804: 1/52.0, 805: 1/(365*24), 806: 1/(365*24*60)}.get(
               int(unit) if str(unit).strip().isdigit() else 801, 1.0)
    yrs = v * fac
    if yrs <= 0 or yrs > 120:
        return None
    return round(yrs, 2)


def slim(r):
    p = r.get('patient', {})
    drugs = [{'m': d.get('medicinalproduct', ''), 'r': d.get('drugcharacterization'),
              'i': d.get('drugindication', '')} for d in p.get('drug', [])]
    raw_age = p.get('patientonsetage')
    age_unit = p.get('patientonsetageunit')
    return {'id': r.get('safetyreportid'), 'v': r.get('safetyreportversion'),
            'dup': r.get('duplicate'), 'rdup': r.get('reportduplicate'),
            'date': r.get('receivedate'), 'sex': p.get('patientsex'),
            'age_raw': raw_age, 'age_unit': age_unit,
            'age_years': _age_years(raw_age, age_unit),
            'drugs': drugs,
            'ae': [x.get('reactionmeddrapt', '') for x in p.get('reaction', [])]}


def _version_key(obj):
    """Sortable key for the de-duplication rule: highest safetyreportversion wins."""
    v = obj.get('v')
    try:
        return int(v)
    except (TypeError, ValueError):
        return -1


def load_existing(paths):
    """Merge existing sources by safetyreportid.

    De-duplication rule: for a repeated id keep the row with the highest
    safetyreportversion (``v``); ties keep the first encountered. Returns
    ``(rows_by_id, stats)`` where rows_by_id maps id -> row and stats records
    how many duplicate/blank rows were collapsed.
    """
    rows_by_id = {}
    stats = {'sources': [], 'lines_read': 0, 'blank_id': 0, 'duplicates_merged': 0}
    for path in paths:
        if not path or not os.path.exists(path):
            continue
        stats['sources'].append(path)
        with open(path, encoding='utf-8') as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                stats['lines_read'] += 1
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                rid = obj.get('id')
                if not rid:
                    stats['blank_id'] += 1
                    continue
                if rid in rows_by_id:
                    stats['duplicates_merged'] += 1
                    if _version_key(obj) > _version_key(rows_by_id[rid]):
                        rows_by_id[rid] = obj
                else:
                    rows_by_id[rid] = obj
    return rows_by_id, stats


def write_rows_atomic(path, rows_by_id):
    """Write merged rows to a fresh temp file, then atomically replace target.

    Writing a brand-new temp file (never append) is the core of the P0-1 fix.
    """
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as out:
        for rid in sorted(rows_by_id):  # deterministic order
            out.write(json.dumps(rows_by_id[rid], ensure_ascii=False) + '\n')
            out.flush()
    os.replace(tmp, path)


def verify(path, expected_ids):
    """Read back the written file and assert count/id-set/uniqueness."""
    seen = set()
    n = 0
    with open(path, encoding='utf-8') as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            rid = obj.get('id')
            assert rid, 'row with blank id in output'
            assert rid not in seen, 'duplicate id in output: %s' % rid
            seen.add(rid)
            n += 1
    assert seen == set(expected_ids), 'id set mismatch: missing=%d extra=%d' % (
        len(set(expected_ids) - seen), len(seen - set(expected_ids)))
    return n


def main(fetch_fn=None, out=None, audit=None, resume_sources=None, months=None):
    """Run extraction.

    ``fetch_fn`` is injectable for offline tests; ``months`` (list of (y,m))
    limits the calendar range for tests. Production calls main() with no args.
    """
    fetch_fn = fetch_fn or fetch
    out = out or CASES
    audit = audit or AUDIT
    if resume_sources is None:
        resume_sources = [os.path.join(WORK_DIR, b) for b in BACKUP_NAMES] + [out]

    # 1-2. Read + merge every existing source by id (explicit de-dup rule).
    rows_by_id, merge_stats = load_existing(resume_sources)
    seen_ids = set(rows_by_id)
    print('RESUME merged rows: %d (sources: %s)' % (len(seen_ids), merge_stats['sources']), flush=True)

    # 3. Download missing records into memory (never append to a live file).
    month_audit = []
    new_written = 0
    if months is None:
        months = [(y, m) for y in range(2019, 2027) for m in range(1, 13)
                  if not (y == 2026 and m > 9)]
    for y, m in months:
        lo = '%04d%02d01' % (y, m)
        hi = '%04d%02d%02d' % (y, m, calendar.monthrange(y, m)[1])
        s = '%s AND receivedate:[%s TO %s]' % (ICI_S, lo, hi)
        fails = [0]
        first = fetch_fn(s, 0, 500, fails)
        n = first.get('meta', {}).get('results', {}).get('total', 0)
        if not n:
            month_audit.append({'month': lo[:6], 'total': 0, 'pulled': 0,
                                'complete': True, 'failures': fails[0]})
            continue
        recs = list(first.get('results', []))
        skip = 500
        while skip < n:
            more = fetch_fn(s, skip, 500, fails)
            page = more.get('results', [])
            if not page:
                raise RuntimeError('Short page at %s skip=%d' % (lo[:6], skip))
            recs.extend(page)
            skip += 500
        if len(recs) < n:
            raise RuntimeError('Incomplete month %s: total=%d pulled=%d' % (lo[:6], n, len(recs)))
        added = 0
        for r in recs:
            obj = slim(r)
            rid = obj['id']
            if not rid or rid in seen_ids:
                continue
            rows_by_id[rid] = obj
            seen_ids.add(rid)
            added += 1
        new_written += added
        month_audit.append({'month': lo[:6], 'query': s, 'total': n,
                            'pulled': len(recs), 'new_written': added,
                            'complete': True, 'failures': fails[0]})
        print('month', lo[:6], 'total', n, 'pulled', len(recs), 'new', added, flush=True)

    # 4-5. Write a fresh file, verify, then atomically replace the target.
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    write_rows_atomic(out, rows_by_id)
    final_n = verify(out, seen_ids)
    json.dump({'records_written_this_run': new_written,
               'records_in_output': final_n,
               'resume_merged_from': merge_stats,
               'months': month_audit,
               'caseid_note': 'openFDA drug/event has no caseid field; id=safetyreportid'},
              open(audit, 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
    print('EXTRACTION DONE new=%d total=%d' % (new_written, final_n), flush=True)
    return {'new': new_written, 'total': final_n, 'merge': merge_stats}


if __name__ == '__main__':
    main()

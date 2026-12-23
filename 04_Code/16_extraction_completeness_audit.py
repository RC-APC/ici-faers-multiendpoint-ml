# -*- coding: utf-8 -*-
"""Per-month openFDA API total versus extracted record count verification."""
import os
# --- Path configuration (override via environment variables) ---
BASE_DIR = os.environ.get('FAERS_ML_DIR', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK_DIR = os.environ.get('FAERS_WORK_DIR', os.path.dirname(os.path.abspath(__file__)))
CASES = os.environ.get('FAERS_CASES_JSONL', os.path.join(WORK_DIR, 'faers_ici_reports.jsonl'))

import json, urllib.request, urllib.parse, time, calendar, collections, os

API = 'https://api.fda.gov/drug/event.json'
ICI = ['nivolumab','pembrolizumab','atezolizumab','ipilimumab',
       'durvalumab','avelumab','cemiplimab','tremelimumab']
ICI_S = "patient.drug.medicinalproduct:(%s)" % " OR ".join(ICI)
CASES = os.environ.get('FAERS_CASES_JSONL', os.path.join(WORK_DIR, 'faers_ici_reports.jsonl'))
OUT = os.path.join(BASE_DIR, 'extraction_completeness.json')

def api_total(search, retries=3):
    u = API + '?search=' + urllib.parse.quote(search) + '&limit=1'
    for i in range(retries):
        try:
            req = urllib.request.Request(u, headers={'User-Agent':'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=60) as r:
                d = json.loads(r.read().decode())
            return d.get('meta', {}).get('results', {}).get('total', 0)
        except Exception as e:
            if '404' in str(e): return 0
            time.sleep(2 * (i + 1))
    return None

# extracted counts by receivedate month
ext = collections.Counter()
schema_keys = set()
with open(CASES, encoding='utf-8') as f:
    for line in f:
        r = json.loads(line)
        schema_keys.update(r.keys())
        dt = r.get('date') or ''
        if len(dt) >= 6:
            ext[dt[:6]] += 1

rows = []
for y in range(2019, 2027):
    if y == 2027: break
    for m in range(1, 13):
        if y == 2026 and m > 9: continue
        lo = "%04d%02d01" % (y, m)
        hi = "%04d%02d%02d" % (y, m, calendar.monthrange(y, m)[1])
        s = "%s AND receivedate:[%s TO %s]" % (ICI_S, lo, hi)
        total = api_total(s)
        got = ext.get(lo[:6], 0)
        rows.append({'month': lo[:6], 'api_total': total, 'extracted': got,
                     'pct': round(100.0 * got / total, 1) if total else None})
        print(lo[:6], 'api', total, 'extracted', got,
              f"{100.0*got/total:.1f}%" if total else 'n/a', flush=True)
        time.sleep(0.25)

bad = [r for r in rows if r['api_total'] and (r['pct'] is None or r['pct'] < 99)]
summary = {
    'check_date': time.strftime('%Y-%m-%d'),
    'n_months': len(rows),
    'total_api': sum(r['api_total'] or 0 for r in rows),
    'total_extracted': sum(r['extracted'] for r in rows),
    'months_below_99pct': bad,
    'query_failures': [r for r in rows if r['api_total'] is None],
    'saved_schema_keys': sorted(schema_keys),
    'caseid_field_present': 'caseid' in schema_keys,
    'identifier_note': ('openFDA drug/event API exposes safetyreportid and '
        'reportduplicate.duplicatenumb but no independent caseid field; '
        'slim() stored safetyreportid as id and duplicate flags only.'),
    'months': rows,
}
json.dump(summary, open(OUT, 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
print('SAVED', OUT, flush=True)
print('SUMMARY total_api', summary['total_api'], 'total_extracted', summary['total_extracted'],
      'bad_months', len(bad), 'query_failures', len(summary['query_failures']), flush=True)

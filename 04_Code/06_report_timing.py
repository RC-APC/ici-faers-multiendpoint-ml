# -*- coding: utf-8 -*-
"""Early/late co-reporting by endpoint and stratum."""
import os, json, collections, math

PKG = os.environ.get("FAERS_ML_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CASES = os.path.join(PKG, "07_Analytic_Data", "faers_ici_reports.jsonl")
TIMEF = os.path.join(PKG, "07_Analytic_Data", "report_time_fields.jsonl")
OUT = os.path.join(PKG, "03_Statistics_JSON", "timing_results.json")
EX = json.load(open(os.path.join(PKG, "03_Statistics_JSON", "exact_endpoint_results.json"), encoding="utf8"))
ENDPOINTS = {ep: (v["family"], v["meddra_pt"]) for ep, v in EX["endpoint_dictionary"].items()}
BANDS = [(0,30,"<=30d"),(31,90,"31-90d"),(91,365,"91-365d"),(366,10**9,">365d")]

GC = ['dexamethasone','prednisone','prednisolone','methylprednisolone','hydrocortisone','cortisone','betamethasone','deflazacort']
ISM = ['azathioprine','mycophenolate','tacrolimus','cyclosporine','leflunomide','sulfasalazine','hydroxychloroquine','infliximab','adalimumab','etanercept','tocilizumab','ustekinumab','vedolizumab','natalizumab','sirolimus']
CHRONIC = ['rheumatoid arthritis','systemic lupus','asthma','chronic obstructive','psoriasis','ankylosing spondylitis','polymyalgia','transplant','adrenal insufficiency','multiple sclerosis','giant cell arteritis','sarcoidosis','autoimmune hepatitis','dermatomyositis','polymyositis']

def norm(s): return (s or '').lower().strip(' .')
def hit_set(aes, tset): return any(a in tset for a in aes)

def dedup_keep(recs):
    groups = collections.defaultdict(list); ids = set()
    for r in recs:
        rd = r.get('rdup'); dn = None
        if isinstance(rd, dict): dn = rd.get('duplicatenumb')
        elif isinstance(rd, list):
            for it in rd:
                if isinstance(it, dict) and it.get('duplicatenumb'):
                    dn = it['duplicatenumb']; break
        if dn: groups[dn].append(r)
        else: ids.add(str(r.get('id')))
    for dn, rs in groups.items():
        def vk(o):
            try: return int(o.get('v') or 1)
            except: return -1
        ids.add(str(max(rs, key=vk).get('id')))
    return ids

def assign_group(rec):
    meds = [norm(d.get('m','')) for d in rec.get('drugs',[])]
    inds = [norm(i) for d in rec.get('drugs',[]) for i in [d.get('i','')]]
    hg = any(any(g in m for g in GC) for m in meds)
    chronic = (any(any(s in m for s in ISM) for m in meds) or any(any(t in i for t in CHRONIC) for i in inds))
    return 'A' if not hg else ('C' if chronic else 'B')

def band_of(t):
    for lo, hi, name in BANDS:
        if lo <= t <= hi: return name
    return None

def wilson(k, n, z=1.96):
    if n == 0: return (0.0, 0.0)
    p = k/n; d = 1 + z*z/n; c = (p + z*z/(2*n))/d
    h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/d
    return (max(0,c-h), min(1,c+h))

def rr_ci(k1,n1,k0,n0):
    if min(k1,k0) == 0 or n1==0 or n0==0: return (None,None,None)
    p1,p0 = k1/n1, k0/n0; rr = p1/p0
    se = math.sqrt(1/k1 - 1/n1 + 1/k0 - 1/n0)
    return (rr, rr*math.exp(-1.96*se), rr*math.exp(1.96*se))

def main():
    timef = {}
    for line in open(TIMEF, encoding='utf-8'):
        o = json.loads(line); timef[str(o['id'])] = o
    recs = [json.loads(l) for l in open(CASES, encoding='utf-8')]
    keep = dedup_keep(recs); by_id = {str(r.get('id')): r for r in recs}
    tot_dedup = len(keep); n_lookup = 0; n_valid = 0; rows = []
    for rid in keep:
        tf = timef.get(rid)
        if not tf: continue
        n_lookup += 1; t = tf.get('ttr_days')
        if t is None or t < -30 or t > 3650: continue
        n_valid += 1; rec = dict(by_id[rid])
        rec['ae'] = [norm(a) for a in rec.get('ae', [])]
        rows.append((rid, t, assign_group(rec), rec))
    print('dedup', tot_dedup, 'lookup', n_lookup, 'valid', n_valid, flush=True)
    audit = {'deduplicated_cases': tot_dedup, 'matched_in_time_lookup': n_lookup,
             'valid_ttr_-30_to_3650': n_valid,
             'coverage_pct': round(100.0*n_valid/tot_dedup,2),
             'lookup_coverage_pct': round(100.0*n_valid/n_lookup,2) if n_lookup else 0,
             'band_n': {name: sum(1 for _,t,_,_ in rows if band_of(t)==name) for _,_,name in BANDS},
             'band_n_by_group': {g: {name: sum(1 for _,t,gg,_ in rows if gg==g and band_of(t)==name) for _,_,name in BANDS} for g in 'ABC'}}
    results = {}
    for ep, (family, terms) in ENDPOINTS.items():
        tset = set(t.lower().strip(' .') for t in terms)
        by_band = {}
        for lo, hi, name in BANDS:
            sub = [(t, rec) for _,t,g,rec in rows if band_of(t)==name]
            n = len(sub); k = sum(1 for t,rec in sub if hit_set(rec.get('ae',[]), tset))
            lo_ci, hi_ci = wilson(k,n)
            by_band[name] = {'n':n, 'pos':k, 'rate': round(k/n,4) if n else None, 'ci':[round(lo_ci,4), round(hi_ci,4)]}
        early = [(t,rec) for _,t,g,rec in rows if t<=90]; late = [(t,rec) for _,t,g,rec in rows if t>90]
        k1 = sum(1 for t,rec in early if hit_set(rec.get('ae',[]), tset))
        k0 = sum(1 for t,rec in late if hit_set(rec.get('ae',[]), tset))
        rr, rlo, rhi = rr_ci(k1,len(early),k0,len(late))
        by_group = {}
        for g in 'ABC':
            ge = [(t,rec) for _,t,gg,rec in rows if gg==g and t<=90]
            gl = [(t,rec) for _,t,gg,rec in rows if gg==g and t>90]
            gk1 = sum(1 for t,rec in ge if hit_set(rec.get('ae',[]),tset))
            gk0 = sum(1 for t,rec in gl if hit_set(rec.get('ae',[]),tset))
            grr, grlo, grhi = rr_ci(gk1,len(ge),gk0,len(gl))
            by_group[g] = {'early_n':len(ge),'early_pos':gk1,'late_n':len(gl),'late_pos':gk0,
                           'early_rate':round(gk1/len(ge),4) if ge else None,
                           'late_rate':round(gk0/len(gl),4) if gl else None,
                           'rr':round(grr,3) if grr else None,
                           'ci':[round(grlo,3),round(grhi,3)] if grr else None}
        results[ep] = {'family':family, 'by_band':by_band,
                       'early_le90':{'n':len(early),'pos':k1,'rate':round(k1/len(early),4)},
                       'late_gt90':{'n':len(late),'pos':k0,'rate':round(k0/len(late),4)},
                       'early_vs_late_rr':round(rr,3) if rr else None,
                       'rr_ci':[round(rlo,3),round(rhi,3)] if rr else None,
                       'by_group':by_group}
    json.dump({'audit':audit, 'endpoints':results,
               'definition':('ttr = receivedate - earliest ICI drugstartdate; report-timing proxy, NOT time to AE onset; '
                             'exact MedDRA PT endpoint labels (openFDA PT strings)')},
              open(OUT,'w',encoding='utf-8'), indent=2, ensure_ascii=False)
    print('WROTE', OUT, flush=True)
    for ep in ['drug_ineffective','disease_progression','neoplasm_progression','ir_colitis','ir_pneumonitis','ir_hepatitis','ir_thyroiditis','infection','death']:
        v = results[ep]
        print('%-22s early %.3f late %.3f OPR %s %s' % (ep, v['early_le90']['rate'], v['late_gt90']['rate'], v['early_vs_late_rr'], v['rr_ci']))

if __name__ == '__main__':
    main()

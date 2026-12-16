"""
AI-HTA project, Step 1: harvest from Dimensions (dimcli).

Query A: HTA terms AND AI keywords            (title + abstract)
Query B: HTA terms AND FoR 4602/4611          (title + abstract + FoR)
Both run per year 2000-2026, type = article. Union on publication id.
Then: linked grants (supporting_grant_ids) and policy documents citing the corpus.

Run from the AI-HTA folder:
    python scripts/01_harvest.py
Outputs go to AI-HTA/data/ (CSV) and AI-HTA/data/raw/ (JSONL provenance).
"""
import json, os, sys, time
import pandas as pd
import dimcli

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data")
RAW = os.path.join(OUT, "raw")
os.makedirs(RAW, exist_ok=True)
YEARS = range(2000, 2027)

# ---------------------------------------------------------------- query terms
HTA_CORE = [
    "health technology assessment", "health technology assessments",
    "healthcare technology assessment", "healthcare technology assessments",
    "health care technology assessment", "health care technology assessments",
    "health technology appraisal", "health technology appraisals",
    "medical technology assessment", "medical technology assessments",
    "health technology reassessment", "health technology re-assessment",
    "early health technology assessment", "hospital-based health technology assessment",
    "hospital based health technology assessment", "rapid health technology assessment",
    "mini-HTA", "mini HTA", "HTA", "HTAs",
    "technology assessment", "technology assessments",
    "technology appraisal", "technology appraisals",
    "value assessment", "value assessments",
    "comparative effectiveness assessment", "comparative effectiveness assessments",
    "coverage decision", "coverage decisions",
    "reimbursement decision", "reimbursement decisions", "coverage and reimbursement",
    "horizon scanning",
    "joint clinical assessment", "joint clinical assessments", "EUnetHTA",
    "HTA agency", "HTA agencies", "HTA body", "HTA bodies",
    "National Institute for Health and Care Excellence",
]
HTA_ECON = [
    "economic evaluation", "economic evaluations",
    "health economic evaluation", "health economic evaluations",
    "cost-effectiveness", "cost effectiveness",
    "cost-utility", "cost utility", "budget impact", "QALY", "QALYs", "payer", "payers",
]
AI_TERMS = [
    "artificial intelligence", "AI", "machine learning", "machine-learning",
    "deep learning", "deep-learning", "large language model", "large language models",
    "LLM", "LLMs", "generative AI", "ChatGPT", "natural language processing",
    "computer vision",
]

def orblock(terms):
    return "(" + " OR ".join(f'"{t}"' for t in terms) + ")"

HTA_BLOCK = orblock(HTA_CORE + HTA_ECON)
AI_BLOCK = orblock(AI_TERMS)

PUB_FIELDS = ("id+doi+title+abstract+year+date+type+document_type+journal_title_raw"
              "+times_cited+recent_citations+field_citation_ratio+relative_citation_ratio"
              "+category_for_2020+mesh_terms+research_orgs+research_org_countries"
              "+funders+supporting_grant_ids+reference_ids+authors_count+open_access")

# ---------------------------------------------------------------- helpers
dimcli.login()          # uses the key stored in ~/.dimensions/dsl.ini
dsl = dimcli.Dsl()

def run_iter(q, key):
    res = dsl.query_iterative(q, limit=1000, verbose=False, pause=1)
    j = res.json
    if j.get("errors"):
        sys.exit(f"DSL error:\n{q}\n{j['errors']}")
    return j.get(key, [])

def run_one(q):
    for attempt in range(5):
        res = dsl.query(q, verbose=False)
        j = res.json
        if not j.get("errors"):
            return j
        time.sleep(5 * (attempt + 1))
    sys.exit(f"DSL error:\n{q}\n{j['errors']}")

def dump_jsonl(recs, name):
    with open(os.path.join(RAW, name), "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")

# ---------------------------------------------------------------- preflight
pf = run_one(f'search publications in title_abstract_only for """{HTA_BLOCK} AND {AI_BLOCK}""" '
             f'where year = 2024 and type = "article" return publications[{PUB_FIELDS}] limit 5')
print("preflight OK; 2024 Query A total =", pf["_stats"]["total_count"])

# ---------------------------------------------------------------- Query A
pubs, log = {}, []
for y in YEARS:
    q = (f'search publications in title_abstract_only for """{HTA_BLOCK} AND {AI_BLOCK}""" '
         f'where year = {y} and type = "article" return publications[{PUB_FIELDS}]')
    recs = run_iter(q, "publications")
    for r in recs:
        pubs.setdefault(r["id"], r).setdefault("_routes", set()).add("A")
    log.append(("A", y, len(recs)))
    print("A", y, len(recs))

# ---------------------------------------------------------------- FoR ids for 4602 / 4611
for_ids = {}
for r in pubs.values():
    for c in r.get("category_for_2020") or []:
        if c.get("name", "").startswith(("4602", "4611")):
            for_ids[c["id"]] = c["name"]
print("FoR ids used for Query B:", for_ids)
if not for_ids:
    sys.exit("Could not find FoR 4602/4611 ids in Query A results.")
id_list = "[" + ",".join(f'"{i}"' for i in for_ids) + "]"

# ---------------------------------------------------------------- Query B
for y in YEARS:
    q = (f'search publications in title_abstract_only for """{HTA_BLOCK}""" '
         f'where year = {y} and type = "article" and category_for_2020.id in {id_list} '
         f'return publications[{PUB_FIELDS}]')
    recs = run_iter(q, "publications")
    for r in recs:
        pubs.setdefault(r["id"], r).setdefault("_routes", set()).add("B")
    log.append(("B", y, len(recs)))
    print("B", y, len(recs))

for r in pubs.values():
    r["_routes"] = "+".join(sorted(r["_routes"]))
P = list(pubs.values())
dump_jsonl(P, "publications.jsonl")
pd.DataFrame(log, columns=["route", "year", "n"]).to_csv(os.path.join(OUT, "query_log.csv"), index=False)
print("union publications:", len(P))

# ---------------------------------------------------------------- publication tables
def j(x):
    return "; ".join(map(str, x)) if isinstance(x, list) else x

rows, orgs, fors, refs, pfun = [], [], [], [], []
for r in P:
    rows.append({
        "pub_id": r["id"], "doi": r.get("doi"), "year": r.get("year"), "date": r.get("date"),
        "type": r.get("type"), "document_type": r.get("document_type"),
        "journal": r.get("journal_title_raw"), "title": r.get("title"), "abstract": r.get("abstract"),
        "times_cited": r.get("times_cited"), "recent_citations": r.get("recent_citations"),
        "fcr": r.get("field_citation_ratio"), "rcr": r.get("relative_citation_ratio"),
        "authors_count": r.get("authors_count"), "open_access": j(r.get("open_access")),
        "mesh_terms": j(r.get("mesh_terms")), "n_grants": len(r.get("supporting_grant_ids") or []),
        "n_refs": len(r.get("reference_ids") or []), "routes": r["_routes"],
    })
    for o in r.get("research_orgs") or []:
        orgs.append({"pub_id": r["id"], "org_id": o.get("id"), "org_name": o.get("name"),
                     "country": o.get("country_name"), "org_types": j(o.get("types"))})
    for c in r.get("category_for_2020") or []:
        fors.append({"pub_id": r["id"], "for_id": c.get("id"), "for_name": c.get("name")})
    for ref in r.get("reference_ids") or []:
        refs.append({"pub_id": r["id"], "ref_id": ref})
    for f in r.get("funders") or []:
        pfun.append({"pub_id": r["id"], "funder_id": f.get("id"), "funder_name": f.get("name"),
                     "country": f.get("country_name")})

pd.DataFrame(rows).to_csv(os.path.join(OUT, "publications.csv"), index=False)
pd.DataFrame(orgs).to_csv(os.path.join(OUT, "pub_orgs.csv"), index=False)
pd.DataFrame(fors).to_csv(os.path.join(OUT, "pub_for.csv"), index=False)
pd.DataFrame(refs).to_csv(os.path.join(OUT, "pub_refs.csv"), index=False)
pd.DataFrame(pfun).to_csv(os.path.join(OUT, "pub_funders.csv"), index=False)

pg = [{"pub_id": r["id"], "grant_id": g} for r in P for g in (r.get("supporting_grant_ids") or [])]
pd.DataFrame(pg).to_csv(os.path.join(OUT, "pub_grants.csv"), index=False)

# ---------------------------------------------------------------- grants
gids = sorted({x["grant_id"] for x in pg})
G = []
for i in range(0, len(gids), 250):
    chunk = "[" + ",".join(f'"{g}"' for g in gids[i:i + 250]) + "]"
    q = (f"search grants where id in {chunk} "
         f"return grants[id+title+abstract+start_year+end_year+funding_usd+funders]")
    G += run_iter(q, "grants")
    print("grants", min(i + 250, len(gids)), "/", len(gids))
dump_jsonl(G, "grants.jsonl")
pd.DataFrame([{"grant_id": g["id"], "title": g.get("title"), "start_year": g.get("start_year"),
               "end_year": g.get("end_year"), "funding_usd": g.get("funding_usd")} for g in G]
             ).to_csv(os.path.join(OUT, "grants.csv"), index=False)
pd.DataFrame([{"grant_id": g["id"], "funder_id": f.get("id"), "funder_name": f.get("name"),
               "country": f.get("country_name"), "funder_types": j(f.get("types"))}
              for g in G for f in (g.get("funders") or [])]
             ).to_csv(os.path.join(OUT, "grant_funders.csv"), index=False)

# ---------------------------------------------------------------- policy documents
pids = [r["id"] for r in P]
D = {}
for i in range(0, len(pids), 250):
    chunk = "[" + ",".join(f'"{p}"' for p in pids[i:i + 250]) + "]"
    q = (f"search policy_documents where publication_ids in {chunk} "
         f"return policy_documents[id+title+year+date_inserted+publisher_org+publication_ids]")
    for d in run_iter(q, "policy_documents"):
        D[d["id"]] = d
    print("policy", min(i + 250, len(pids)), "/", len(pids), "docs so far", len(D))
D = list(D.values())
dump_jsonl(D, "policy_documents.jsonl")
pset = set(pids)
pd.DataFrame([{"policy_id": d["id"], "title": d.get("title"), "year": d.get("year"),
               "publisher_id": (d.get("publisher_org") or {}).get("id"),
               "publisher_name": (d.get("publisher_org") or {}).get("name"),
               "publisher_country": (d.get("publisher_org") or {}).get("country_name"),
               "publisher_types": j((d.get("publisher_org") or {}).get("types"))} for d in D]
             ).to_csv(os.path.join(OUT, "policy_documents.csv"), index=False)
pd.DataFrame([{"policy_id": d["id"], "pub_id": p} for d in D
              for p in (d.get("publication_ids") or []) if p in pset]
             ).to_csv(os.path.join(OUT, "pub_policy.csv"), index=False)

print("\nDONE")
print("publications", len(P), "| grants", len(G), "| policy docs", len(D))

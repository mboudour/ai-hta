"""
AI-HTA project, Step 1c: AI-for-HTA supplementary harvest (Query C).
(evidence-synthesis / HEOR task terms) AND (AI / automation terms), title+abstract,
articles 2000-2026, plus linked grants and citing policy documents.
Outputs go to AI-HTA/data_c/ with the same tables as data/.

Run from the AI-HTA folder:
    python scripts/01c_harvest_aiforhta.py
"""
import json, os, sys, time
import pandas as pd
import dimcli

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data_c")
RAW = os.path.join(OUT, "raw")
os.makedirs(RAW, exist_ok=True)
YEARS = range(2000, 2027)

TASK = [
    "title and abstract screening", "abstract screening", "citation screening",
    "literature screening", "screening automation", "screening workload",
    "automated screening", "automatic screening", "study selection",
    "automated data extraction", "automatic data extraction", "data extraction automation",
    "automated risk of bias", "risk of bias automation",
    "evidence synthesis", "systematic review automation", "automation of systematic reviews",
    "living systematic review", "living systematic reviews", "living evidence", "rapid review",
    "rapid reviews", "systematic literature review", "systematic literature reviews",
    "health economic model", "health economic models", "health economic modelling",
    "health economic modeling", "economic modelling", "economic modeling",
    "decision-analytic model", "decision analytic model", "cost-effectiveness model",
    "health economics and outcomes research", "HEOR",
    "technology assessment", "health technology assessment",
]
AI = [
    "large language model", "large language models", "LLM", "LLMs", "GPT-4", "GPT-4o",
    "ChatGPT", "generative AI", "generative artificial intelligence",
    "natural language processing", "text mining", "active learning",
    "machine learning", "machine-learning", "artificial intelligence", "deep learning",
    "automation", "automated", "semi-automated",
]
orb = lambda ts: "(" + " OR ".join(f'"{t}"' for t in ts) + ")"
QTXT = f"{orb(TASK)} AND {orb(AI)}"

PUB_FIELDS = ("id+doi+title+abstract+year+date+type+document_type+journal_title_raw"
              "+times_cited+recent_citations+field_citation_ratio+relative_citation_ratio"
              "+category_for_2020+mesh_terms+research_orgs+research_org_countries"
              "+funders+supporting_grant_ids+reference_ids+authors_count+open_access")

dimcli.login()          # uses the key stored in ~/.dimensions/dsl.ini
dsl = dimcli.Dsl()

def q_try(template, field_sets, key, limits=(1000, 500, 200, 100, 50)):
    """Try field sets; on server errors retry with smaller page sizes."""
    last = None
    for fs in field_sets:
        q = template.format(fields=fs)
        field_error = False
        for lim in limits:
            for attempt in range(3):
                try:
                    j = dsl.query_iterative(q, limit=lim, verbose=False, pause=1).json
                except Exception as e:
                    last = str(e); time.sleep(10 * (attempt + 1)); continue
                err = j.get("errors")
                if not err:
                    return j.get(key, []), fs
                last = err
                if "internal server error" in str(err).lower() or "batch" in str(err).lower():
                    time.sleep(10 * (attempt + 1)); continue
                field_error = True; break
            if field_error: break
            print(f"   retrying with page size < {lim}")
    sys.exit(f"Failed for {key}.\nLast error: {last}")

def j(x):
    return "; ".join(map(str, x)) if isinstance(x, list) else x

# ---------------------------------------------------------------- publications
P, log = {}, []
YDIR = os.path.join(RAW, "years"); os.makedirs(YDIR, exist_ok=True)
for y in YEARS:
    yf = os.path.join(YDIR, f"{y}.jsonl")
    if os.path.exists(yf):                       # resume: year already harvested
        recs = [json.loads(l) for l in open(yf)]
    else:
        recs, _ = q_try('search publications in title_abstract_only for """' + QTXT + '""" '
                        f'where year = {y} and type = "article" return publications[{{fields}}]',
                        [PUB_FIELDS], "publications", limits=(500, 200, 100, 50))
        with open(yf, "w") as f:
            for r in recs: f.write(json.dumps(r) + "\n")
    for r in recs: P[r["id"]] = r
    log.append((y, len(recs))); print("C", y, len(recs))
P = list(P.values())
with open(os.path.join(RAW, "publications.jsonl"), "w") as f:
    for r in P: f.write(json.dumps(r) + "\n")
pd.DataFrame(log, columns=["year", "n"]).to_csv(os.path.join(OUT, "query_log.csv"), index=False)

rows, orgs, fors, refs, pfun, pg = [], [], [], [], [], []
for r in P:
    rows.append({"pub_id": r["id"], "doi": r.get("doi"), "year": r.get("year"), "date": r.get("date"),
                 "type": r.get("type"), "document_type": r.get("document_type"),
                 "journal": r.get("journal_title_raw"), "title": r.get("title"), "abstract": r.get("abstract"),
                 "times_cited": r.get("times_cited"), "recent_citations": r.get("recent_citations"),
                 "fcr": r.get("field_citation_ratio"), "rcr": r.get("relative_citation_ratio"),
                 "authors_count": r.get("authors_count"), "open_access": j(r.get("open_access")),
                 "mesh_terms": j(r.get("mesh_terms")), "n_grants": len(r.get("supporting_grant_ids") or []),
                 "n_refs": len(r.get("reference_ids") or []), "routes": "C"})
    for o in r.get("research_orgs") or []:
        orgs.append({"pub_id": r["id"], "org_id": o.get("id"), "org_name": o.get("name"),
                     "country": o.get("country_name"), "org_types": j(o.get("types"))})
    for c in r.get("category_for_2020") or []:
        fors.append({"pub_id": r["id"], "for_id": c.get("id"), "for_name": c.get("name")})
    for ref in r.get("reference_ids") or []:
        refs.append({"pub_id": r["id"], "ref_id": ref})
    for fu in r.get("funders") or []:
        pfun.append({"pub_id": r["id"], "funder_id": fu.get("id"), "funder_name": fu.get("name"),
                     "country": fu.get("country_name")})
    for g in r.get("supporting_grant_ids") or []:
        pg.append({"pub_id": r["id"], "grant_id": g})
for name, rows_ in [("publications", rows), ("pub_orgs", orgs), ("pub_for", fors),
                    ("pub_refs", refs), ("pub_funders", pfun), ("pub_grants", pg)]:
    pd.DataFrame(rows_).to_csv(os.path.join(OUT, name + ".csv"), index=False)
print("publications:", len(P))

# ---------------------------------------------------------------- grants
gids = sorted({x["grant_id"] for x in pg})
G, used = [], None
for i in range(0, len(gids), 100):
    chunk = "[" + ",".join(f'"{g}"' for g in gids[i:i + 100]) + "]"
    recs, used = q_try("search grants where id in " + chunk + " return grants[{fields}]",
                       [used] if used else ["id+title+start_year+end_year+funding_usd+funders",
                                            "id+title+start_year+funders"], "grants")
    G += recs; print("grants", min(i + 100, len(gids)), "/", len(gids))
pd.DataFrame([{"grant_id": g["id"], "title": g.get("title"), "start_year": g.get("start_year"),
               "end_year": g.get("end_year"), "funding_usd": g.get("funding_usd")} for g in G]
             ).to_csv(os.path.join(OUT, "grants.csv"), index=False)
pd.DataFrame([{"grant_id": g["id"], "funder_id": fu.get("id"), "funder_name": fu.get("name"),
               "country": fu.get("country_name"), "funder_types": j(fu.get("types"))}
              for g in G for fu in (g.get("funders") or [])]
             ).to_csv(os.path.join(OUT, "grant_funders.csv"), index=False)

# ---------------------------------------------------------------- policy documents
pids = [r["id"] for r in P]; pset = set(pids)
D, used = {}, None
for i in range(0, len(pids), 100):
    chunk = "[" + ",".join(f'"{p}"' for p in pids[i:i + 100]) + "]"
    recs, used = q_try("search policy_documents where publication_ids in " + chunk +
                       " return policy_documents[{fields}]",
                       [used] if used else ["id+title+year+publisher_org+publication_ids",
                                            "id+title+year+publication_ids"], "policy_documents")
    for d in recs: D[d["id"]] = d
    if i % 2000 == 0: print("policy", min(i + 100, len(pids)), "/", len(pids), "docs", len(D))
D = list(D.values())
po = lambda d: d.get("publisher_org") or {}
pd.DataFrame([{"policy_id": d["id"], "title": d.get("title"), "year": d.get("year"),
               "publisher_id": po(d).get("id"), "publisher_name": po(d).get("name"),
               "publisher_country": po(d).get("country_name"),
               "publisher_types": j(po(d).get("types"))} for d in D]
             ).to_csv(os.path.join(OUT, "policy_documents.csv"), index=False)
pd.DataFrame([{"policy_id": d["id"], "pub_id": p} for d in D
              for p in (d.get("publication_ids") or []) if p in pset]
             ).to_csv(os.path.join(OUT, "pub_policy.csv"), index=False)
print("\nDONE | publications", len(P), "| grants", len(G), "| policy docs", len(D))

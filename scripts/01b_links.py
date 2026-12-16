"""
AI-HTA project, Step 1b: linked grants and citing policy documents.
Reads data/raw/publications.jsonl and data/pub_grants.csv written by 01_harvest.py.
Tries several field sets so that an unsupported field does not stop the run.

Run from the AI-HTA folder:
    python scripts/01b_links.py
"""
import json, os, sys, time
import pandas as pd
import dimcli

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data")
RAW = os.path.join(OUT, "raw")

dimcli.login()          # uses the key stored in ~/.dimensions/dsl.ini
dsl = dimcli.Dsl()

def q_try(template, field_sets, key):
    """Run template with the first field set Dimensions accepts."""
    last = None
    for fs in field_sets:
        q = template.format(fields=fs)
        for attempt in range(4):
            try:
                j = dsl.query_iterative(q, limit=1000, verbose=False, pause=1).json
            except Exception as e:
                last = str(e); time.sleep(5 * (attempt + 1)); continue
            if j.get("errors"):
                last = j["errors"]; break          # field problem: try next field set
            return j.get(key, []), fs
    sys.exit(f"All field sets failed for {key}.\nLast error: {last}")

def j(x):
    return "; ".join(map(str, x)) if isinstance(x, list) else x

# ---------------------------------------------------------------- grants
pg = pd.read_csv(os.path.join(OUT, "pub_grants.csv"))
gids = sorted(pg.grant_id.dropna().unique())
G_FIELDS = ["id+title+abstract+start_year+end_year+funding_usd+funders",
            "id+title+start_year+end_year+funding_usd+funders",
            "id+title+start_year+funders",
            "id+title+start_year"]
G, used = [], None
for i in range(0, len(gids), 100):
    chunk = "[" + ",".join(f'"{g}"' for g in gids[i:i + 100]) + "]"
    recs, used = q_try("search grants where id in " + chunk + " return grants[{fields}]",
                       [used] if used else G_FIELDS, "grants")
    G += recs
    print("grants", min(i + 100, len(gids)), "/", len(gids), "| fields:", used)
with open(os.path.join(RAW, "grants.jsonl"), "w") as f:
    for g in G: f.write(json.dumps(g) + "\n")
pd.DataFrame([{"grant_id": g["id"], "title": g.get("title"), "start_year": g.get("start_year"),
               "end_year": g.get("end_year"), "funding_usd": g.get("funding_usd")} for g in G]
             ).to_csv(os.path.join(OUT, "grants.csv"), index=False)
pd.DataFrame([{"grant_id": g["id"], "funder_id": f.get("id"), "funder_name": f.get("name"),
               "country": f.get("country_name"), "funder_types": j(f.get("types"))}
              for g in G for f in (g.get("funders") or [])]
             ).to_csv(os.path.join(OUT, "grant_funders.csv"), index=False)

# ---------------------------------------------------------------- policy documents
pids = [json.loads(l)["id"] for l in open(os.path.join(RAW, "publications.jsonl"))]
pset = set(pids)
D_FIELDS = ["id+title+year+publisher_org+publication_ids",
            "id+title+year+publication_ids"]
D, used = {}, None
for i in range(0, len(pids), 100):
    chunk = "[" + ",".join(f'"{p}"' for p in pids[i:i + 100]) + "]"
    recs, used = q_try("search policy_documents where publication_ids in " + chunk +
                       " return policy_documents[{fields}]",
                       [used] if used else D_FIELDS, "policy_documents")
    for d in recs: D[d["id"]] = d
    print("policy", min(i + 100, len(pids)), "/", len(pids), "| docs", len(D), "| fields:", used)
D = list(D.values())
with open(os.path.join(RAW, "policy_documents.jsonl"), "w") as f:
    for d in D: f.write(json.dumps(d) + "\n")
po = lambda d: d.get("publisher_org") or {}
pd.DataFrame([{"policy_id": d["id"], "title": d.get("title"), "year": d.get("year"),
               "publisher_id": po(d).get("id"), "publisher_name": po(d).get("name"),
               "publisher_country": po(d).get("country_name"),
               "publisher_types": j(po(d).get("types"))} for d in D]
             ).to_csv(os.path.join(OUT, "policy_documents.csv"), index=False)
pd.DataFrame([{"policy_id": d["id"], "pub_id": p} for d in D
              for p in (d.get("publication_ids") or []) if p in pset]
             ).to_csv(os.path.join(OUT, "pub_policy.csv"), index=False)

print("\nDONE | grants", len(G), "| policy docs", len(D))

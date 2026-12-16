# ai-hta

AI-for-HTA and HTA-of-AI in Dimensions: thematic structure, bibliographic coupling and institutional linkages of research on artificial intelligence and health technology assessment.

Moses Boudourides (Northwestern University) and Dave K. Marchand (IUCPQ, Université Laval).

Data are not included in this repository. They are harvested from the Dimensions API with the scripts below and shared separately with the authors.

## Pipeline

Run all scripts from the repository root. Dimensions access uses the key stored in `~/.dimensions/dsl.ini`.

| Script | What it does | Writes |
|---|---|---|
| `01_harvest.py` | Queries A and B: HTA/health-economic terms AND AI terms (A), HTA terms AND FoR 4602/4611 (B), 2000–2026 | `data/` |
| `01b_links.py` | Grants and citing policy documents for the A/B corpus | `data/` |
| `01c_harvest_aiforhta.py` | Query C: evidence-synthesis and economic-modelling tasks AND AI/automation terms, with grants and policy documents | `data_c/` |
| `02_clean_hta_ai.py` | High-specificity HTA∩AI corpus (text rules only) | `work/` |
| `02b_clean_ai_for_hta.py` | AI-for-HTA candidates from Query C (text rules only) | `work/` |
| `02c_union_groups.py` | Merges both corpora; labels AI-for-HTA, HTA-of-AI, both | `work/` |
| `03_prepare.py` | Attaches grant, policy and reference links | `work/` |
| `04_regressions.py` | Funding, citation, field citation ratio and policy models | `out/` |
| `05_network.py` | Bibliographic coupling graph, isolation, cross-group coupling, direct citations | `work/` |
| `06_bridge_nmf.py` | Isolation model, bridging test for intersection papers, NMF (K = 2–4) and its agreement with the labels | `work/` |
| `07_robust.py` | Journal- and period-stratified permutation benchmarks; topical benchmark | `work/` |
| `08_validate.py` | Label validation with a keyword-masked classifier; classification of unlabelled papers | `work/` |
| `09_sensitivity.py` | Separation test including classifier-assigned papers | `work/` |
| `10_figure.py` | Quotient graph of the coupling graph by group (pygraphviz) | `out/` |

"""Step 2a: high-specificity HTA∩AI corpus from Queries A/B (text rules only, outcome-blind)."""
import os; os.makedirs("work", exist_ok=True); os.makedirs("out", exist_ok=True)
import pandas as pd, re, numpy as np
F = re.I
p = pd.read_csv('data/publications.csv')
p['txt'] = (p.title.fillna('') + ' . ' + p.abstract.fillna('')).str.replace(r'\s+', ' ', regex=True)
fr = r'hypertension|art[ée]rielle|\bHTAP\b'
hta_ci = (r'(health|healthcare|health care|medical|hospital[- ]based|rapid|early) (health )?technology (re-?)?(assessment|appraisal)s?|'
          r'technology appraisals?|mini[- ]HTA|EUnetHTA|joint clinical assessments?|National Institute for Health and Care Excellence')
hta_cs = r'\bNICE\b|\bCADTH\b|\bIQWiG\b|\bINAHTA\b|\bHTAi\b|\bHTAs?\b'
econ_s = r'economic evaluations?|cost[- ]effectiveness analys|cost[- ]utility|budget impact|\bQALYs?\b|\bICERs?\b|incremental cost|cost[- ]benefit analys|health economic'
generic = r'technology assessments?|value assessments?|comparative effectiveness assessments?|coverage decisions?|reimbursement decisions?|coverage and reimbursement|horizon scanning'
health = r'\bhealth|clinical|patient|medical|hospital|disease|care\b|therap|diagnos|screening|surgery|cancer'
strong = r'artificial intelligence|machine[- ]learning|deep[- ]learning|large language models?|natural language processing|computer vision|generative AI|ChatGPT|\bLLMs?\b'
bad = r'aromatase|insemination|anxiety index|adequate intake|apnea|insufficien|allergic|angiogenesis inhibitor'
p['health'] = p.txt.str.contains(health, flags=F)
p['hta_s'] = (p.txt.str.contains(hta_ci, flags=F) | p.txt.str.contains(hta_cs)) & ~p.txt.str.contains(fr, flags=F)
p['econ_s'] = p.txt.str.contains(econ_s, flags=F) & p.health
p['gen_h'] = p.txt.str.contains(generic, flags=F) & p.health
p['ai_s'] = p.txt.str.contains(strong, flags=F) | ((p.txt.str.count(r'\bAI\b') >= 2) & ~p.txt.str.contains(bad, flags=F))
p['tier2'] = np.select([p.hta_s, p.econ_s, p.gen_h], ['core', 'econ', 'generic'], 'out')
okdoc = p.document_type.isin(['RESEARCH_ARTICLE', 'REVIEW_ARTICLE', 'CONFERENCE_ABSTRACT'])
p['keep'] = okdoc & p.ai_s & p.abstract.notna() & p.tier2.isin(['core', 'econ'])
k = p[p.keep].copy()
k['nt'] = (k.title.str.lower().str.replace(r'^(abstract\s+)?[a-z]{1,4}[\d-]+\s+', '', regex=True)
           .str.replace(r'[^a-z ]', '', regex=True).str.strip().str[:80])
k = k.sort_values('times_cited', ascending=False).drop_duplicates('nt')
k.to_pickle('work/analytic.pkl')
print('HTA∩AI analytic corpus:', len(k), k.tier2.value_counts().to_dict())

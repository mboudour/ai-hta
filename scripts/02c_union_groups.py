"""Step 2c: merge both corpora and label AI-for-HTA / HTA-of-AI / both by text rules."""
import pandas as pd, re, numpy as np
F = re.I
a = pd.read_pickle('work/analytic.pkl'); c = pd.read_pickle('work/pubs_c.pkl'); c = c[c.keep]
cols = ['pub_id','doi','year','document_type','journal','title','abstract','times_cited','recent_citations','fcr','rcr','authors_count','n_grants','n_refs','txt']
a['src'] = 'AB'; c['src'] = 'C'
u = pd.concat([a[cols+['src']], c[cols+['src']]]).groupby('pub_id', as_index=False).agg(
    {**{k: 'first' for k in cols if k != 'pub_id'}, 'src': lambda s: '+'.join(sorted(set(s)))})
u['nt'] = (u.title.str.lower().str.replace(r'^(abstract\s+)?[a-z]{1,4}[\d-]+\s+', '', regex=True)
           .str.replace(r'[^a-z ]', '', regex=True).str.strip().str[:80])
u = u.sort_values('times_cited', ascending=False).drop_duplicates('nt')
AI = (r'(large language models?|\bLLMs?\b|GPT-?[345]\w*|ChatGPT|generative (AI|artificial intelligence)|natural language processing|\bNLP\b|'
      r'text[- ]mining|active learning|machine[- ]learning|deep[- ]learning|artificial intelligence|\bAI\b|automation|automated|semi-?automated|automating|ASReview|DistillerSR|Elicit|Abstrackr|Rayyan|EPPI)')
T = (r'(title(s)?[- ]and[- ]abstract|abstract screening|citation screening|literature screening|record screening|screening (of )?(titles|abstracts|citations|records|the literature)|study selection|'
     r'data extraction|risk[- ]of[- ]bias (assessment|judg\w+|evaluation|tool)|evidence synthesis|knowledge synthesis|evidence surveillance|'
     r'systematic (literature )?reviews? (automation|production|process|screening|workflow|tasks?|methodology|conduct)|'
     r'(conduct|perform|accelerat|automat|support|assist|streamlin|augment)\w* (of )?(the )?(systematic|literature|rapid|living|scoping|targeted) (literature )?reviews?|'
     r'(for|in) (conducting )?(systematic|literature|rapid|living|scoping|targeted) (literature )?reviews|review automation|living (systematic )?reviews?|'
     r'(health )?economic model\w* (automation|replication|generation|development|construction|programming|parameter\w*)|'
     r'(automat|replicat|generat|build|program|construct|adapt)\w* (of )?(the )?(health )?economic models?|model replication|'
     r'HTA (reports?|submissions?|dossiers?|process\w*|activities|agencies|bodies|appraisals?|methods)|health technology assessment (reports?|submissions?|process\w*|activities|agencies|bodies|methods))')
OBJ = (r'((cost[- ]effectiveness|cost[- ]utility|economic evaluation|budget impact|health technology assessment|\bHTA\b|value|assessment|evaluation|appraisal|reimbursement|adoption|regulation|implementation|procurement) of (an? |the )?'
       r'(AI|artificial intelligence|machine[- ]learning|deep[- ]learning|algorithm|software|digital)|'
       r'(AI|artificial intelligence|machine[- ]learning|deep[- ]learning|computer[- ]aided)[- ]?(based|enabled|driven|assisted|powered|guided|supported)?[- ](medical devices?|devices?|technolog\w+|tools?|systems?|software|screening|diagnos\w+|detection|interventions?|solutions?|triage|reading|monitoring|algorithms?))')
ECO = r'(cost[- ]effective\w*|cost[- ]utility|economic evaluation|budget impact|\bQALYs?\b|\bICERs?\b|incremental cost|health technology assessment|\bHTAs?\b|reimburse\w*|value assessment|NICE)'
u['FOR'] = u.txt.str.contains(re.compile(AI + r'.{0,80}' + T + '|' + T + r'.{0,80}' + AI, F))
u['OF'] = u.txt.str.contains(re.compile(OBJ, F)) & u.txt.str.contains(re.compile(ECO, F))
u['group'] = np.select([u.FOR & u.OF, u.FOR, u.OF], ['both', 'AI-for-HTA', 'HTA-of-AI'], 'neither')
u.to_pickle('work/union.pkl')
print(len(u), u.group.value_counts().to_dict())

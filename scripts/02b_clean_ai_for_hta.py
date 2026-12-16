"""Step 2b: AI-for-HTA candidates from Query C (text rules only)."""
import pandas as pd,re,numpy as np
F=re.I
c=pd.read_csv('data_c/publications.csv')
c['txt']=(c.title.fillna('')+' . '+c.abstract.fillna('')).str.replace(r'\s+',' ',regex=True)
c['ti']=c.title.fillna('')
AI=(r'(large language models?|\bLLMs?\b|GPT-?[345]\w*|ChatGPT|generative (AI|artificial intelligence)|natural language processing|\bNLP\b|'
    r'text[- ]mining|active learning|machine[- ]learning|deep[- ]learning|artificial intelligence|\bAI\b|automation|automated|semi-?automated|automating|ASReview|Rayyan|DistillerSR|Elicit)')
# review-production / HTA-production tasks (strict)
PROD=(r'(title(s)?[- ]and[- ]abstract|abstract screening|citation screening|literature screening|screening (of )?(titles|abstracts|citations|records|studies)|'
      r'study selection|data extraction (for|in|from) (systematic|meta|literature|the literature|studies|trials|articles|publications|reviews)|'
      r'risk[- ]of[- ]bias (assessment|judg\w+|evaluation)|evidence synthesis|evidence reviews?|'
      r'(for|in|of|to support|to assist|to accelerate|to automate|to streamline|conduct\w*) (the )?(systematic|literature|rapid|living|scoping) (literature )?reviews?|'
      r'systematic reviews? (automation|production|process|screening|workflow|tasks?)|review automation|living (systematic )?reviews?|'
      r'meta-analys\w+ (automation|production|process|workflow)|'
      r'health economic model\w*|economic models?|economic modell?ing|cost[- ]effectiveness models?|decision[- ]analytic\w* models?|model replication|'
      r'health technology assessments?|\bHTAs?\b|\bHEOR\b|evidence[- ]based (guideline|practice guideline)s? (development|production))')
near=re.compile(AI+r'.{0,100}'+PROD+'|'+PROD+r'.{0,100}'+AI, F)
health=re.compile(r'\bhealth|clinical|medic|patient|disease|biomedical|pharma|drug|trial|epidemiolog|nursing|cochrane|HTA|HEOR|care\b',F)
c['ti_ai']=c.ti.str.contains(AI,flags=F); c['ti_prod']=c.ti.str.contains(PROD,flags=F)
c['near']=c.txt.str.contains(near); c['health']=c.txt.str.contains(health)
ok=c.document_type.isin(['RESEARCH_ARTICLE','REVIEW_ARTICLE','CONFERENCE_ABSTRACT'])&c.abstract.notna()
# title must carry the production task (or both AI and task), and AI must sit near the task in the text
c['keep']=ok&c.health&c.near&c.ti_prod&(c.ti_ai|c.txt.str.contains(near))
print('total',len(c),'keep',c.keep.sum(),' title has both',(c.keep&c.ti_ai).sum())
print(c[c.keep].year.value_counts().sort_index().tail(8).to_dict())
c.to_pickle('work/pubs_c.pkl')

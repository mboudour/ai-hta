import pandas as pd,numpy as np,re,warnings; warnings.filterwarnings('ignore')
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score
u=pd.read_pickle('work/union.pkl')
F=re.I
MASK=re.compile(r'large language models?|\bLLMs?\b|GPT-?\w*|ChatGPT|generative|natural language processing|\bNLP\b|text[- ]mining|active learning|machine[- ]learning|deep[- ]learning|artificial intelligence|\bAI\b|automat\w*|semi-?automated|'
 r'screening|screen\w*|data extraction|extract\w*|risk[- ]of[- ]bias|evidence synthesis|synthes\w*|systematic|reviews?|living|rapid|economic\w*|model\w*|'
 r'cost\w*|effective\w*|utility|budget|QALYs?|ICERs?|incremental|health technology assessments?|\bHTAs?\b|reimburse\w*|value|assessment\w*|evaluation\w*|appraisal\w*|NICE',F)
u['masked']=u.txt.str.replace(MASK,' ',regex=True)
lab=u[u.group.isin(['AI-for-HTA','HTA-of-AI'])]; y=(lab.group=='AI-for-HTA').astype(int).values
cv=StratifiedKFold(5,shuffle=True,random_state=0)
out={}
for col in ['masked','txt']:
    v=TfidfVectorizer(stop_words='english',min_df=3,max_df=.6,ngram_range=(1,2),sublinear_tf=True)
    X=v.fit_transform(lab[col]); p=cross_val_predict(LogisticRegression(C=4,max_iter=2000,class_weight='balanced'),X,y,cv=cv,method='predict_proba')[:,1]
    out[col]=(roc_auc_score(y,p),accuracy_score(y,p>.5)); print(col,'CV AUC=%.3f acc=%.3f'%out[col])
    if col=='masked':
        m=LogisticRegression(C=4,max_iter=2000,class_weight='balanced').fit(X,y); t=np.array(v.get_feature_names_out()); co=m.coef_[0]
        print(' top AI-for-HTA words (masked):',', '.join(t[np.argsort(-co)[:15]])); print(' top HTA-of-AI words (masked):',', '.join(t[np.argsort(co)[:15]]))
        lab=lab.assign(p_masked=p)
# disagreement rate: papers whose masked-text prediction contradicts the rule label at high confidence
dis=((lab.p_masked>.8)&(y==0))|((lab.p_masked<.2)&(y==1)); print('confident disagreements',dis.sum(),'of',len(lab))
# classify unclassified with full-text model
v=TfidfVectorizer(stop_words='english',min_df=3,max_df=.6,ngram_range=(1,2),sublinear_tf=True); X=v.fit_transform(lab.txt)
m=LogisticRegression(C=4,max_iter=2000,class_weight='balanced').fit(X,y)
un=u[u.group=='neither'].copy(); un['p_for']=m.predict_proba(v.transform(un.txt))[:,1]
un['pred']=np.select([un.p_for>=.8,un.p_for<=.2],['AI-for-HTA','HTA-of-AI'],'uncertain')
print(un.pred.value_counts().to_dict())
for g in ['AI-for-HTA','HTA-of-AI','uncertain']:
    print('==',g); 
    for s in un[un.pred==g].title.sample(min(6,(un.pred==g).sum()),random_state=1): print('   ',s[:100])
pd.to_pickle((out,int(dis.sum()),len(lab),un[['pub_id','p_for','pred']]),'work/validate.pkl')

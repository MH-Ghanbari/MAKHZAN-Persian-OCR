"""Word-crop mark classifier, trained on real fit crops; evaluate conservative mark edits."""
import argparse, collections as C, json, math, re, unicodedata as U
from pathlib import Path
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from rapidfuzz.distance import Levenshtein as L
from marks import norm, strip, read, load, score

def features(images):
    # 48x96 grayscale word images. Preserve top/bottom ink distribution.
    x=(255-images.astype(np.float32))/255
    a=x.reshape(-1,8,6,12,8).mean((2,4))
    b=x.mean(2); c=x.mean(1)
    return np.column_stack([a.reshape(len(x),-1),b,c,x.mean((1,2)),(x>.5).mean((1,2))])
def run(root,out):
    torch.set_num_threads(2); D=root/'MAKHZAN_v141/data'; f=read(root/'v126/expanded.json'); X=features(np.load(root/'v126/expanded.npz')['x']); w=read(root/'v125/words.json'); z=np.load(root/'v124/patches.npz')['word'][:,0]; inner=[r for r in w if r['split']=='inner']; dev=[r for r in w if r['split']=='dev100']; assert not {r['group'] for r in f}&{r['group'] for r in inner+dev}
    target=lambda s:int(any(U.combining(c) for c in s)); y=np.array([target(r['word']) for r in f]); yi=np.array([target(r['word']) for r in inner]); sc=StandardScaler().fit(X); X=sc.transform(X); Xi=sc.transform(features(z[[r['patch'] for r in inner]]));Xd=sc.transform(features(z[[r['patch'] for r in dev]])); models={}; devscore={}; inner_metrics={}
    for C0 in [.001,.01,.1]:
        model=LogisticRegression(C=C0,max_iter=500).fit(X,y); p=model.predict_proba(Xi)[:,1];inner_metrics[str(C0)]={'AP':float(average_precision_score(yi,p)),'AUC':float(roc_auc_score(yi,p))};models[C0]=model;devscore[C0]=model.decision_function(Xd)
    c=max(models,key=lambda k:inner_metrics[str(k)]['AP']);p=devscore[c]; print('fit',len(y),int(y.sum()),'inner',len(yi),int(yi.sum()),inner_metrics,'selected',c,flush=True)
    lex=C.defaultdict(C.Counter)
    for r in load(D/'fit_references.jsonl'):
        for w0 in norm(r['reference']).split():lex[strip(w0)][w0]+=1
    base={r['id']:norm(r['pred']['shape_joint_fixed']) for r in read(root/'v122/predictions.json')}; lookup={(r['id'],r['start']):j for j,r in enumerate(dev)};refs={r['id']:norm(r['reference']) for r in load(D/'dev100_references.jsonl')}; old=read(root/'v150/exact_predictions.json');codec={v:int(k) for k,v in read(root/'base/v33/codec.json').items() if int(k)};rows=[]
    for r in old:
        i=r['id'];a=norm(r['pred']['single_fit_benefit_harm_True_0']);aw=list(re.finditer(r'\S+',a));bw=list(re.finditer(r'\S+',base[i]));aa=[strip(m.group()) for m in aw];bb=[strip(m.group()) for m in bw];ops=[];ss=[];ff=[]
        for o in L.opcodes(aa,bb):
            if o.tag!='equal':continue
            for j,k in zip(range(o.src_start,o.src_end),range(o.dest_start,o.dest_end)):
                m=aw[j];b=lookup.get((i,bw[k].start()));w0=m.group()
                if b is None:continue
                forms=lex[strip(w0)]; variants=set(forms)|{strip(w0)}
                for v in sorted(variants):
                    if v==w0 or L.distance(v,w0)>3:continue
                    s=norm(a[:m.start()]+v+a[m.end():]); ops.append((m.start(),m.end(),v));ss.append(s);ff.append((math.log((forms[v]+.15)/(forms[w0]+.15)),(target(v)-target(w0))*p[b]))
        vals=[];post=torch.load(root/'base/v112/posteriors'/f'{i}.pt',weights_only=True);p0=torch.load(root/'base/v59/posteriors'/f'{i}.pt',weights_only=True)[0]
        for lp in [p0,post['persian'],post['arabic']]:
            z0=score(lp,[a]+ss,codec);vals.append(z0[1:]-z0[0])
        f0=np.nan_to_num(np.array(vals).T,nan=-30,posinf=-30,neginf=-30);ff=np.asarray(ff).reshape(-1,2);rows.append(dict(id=i,group=r['group'],base=a,ops=ops,features=np.column_stack([f0,ff]),ss=ss))
    policies={'image':(0,1,0),'lexical':(1,0,0),'image_lexical':(1,1,0),'image_ctc':(0,1,1),'joint':(1,1,1),'joint_light_ctc':(1,1,.25)};th=[-4,-2,-1,0,1,2,4,8,1e9]
    def predict(r,key,t):
        l,v,c=policies[key];f=r['features'];s=r['base'];a=l*f[:,3]+v*f[:,4]+c*f[:,:3].mean(1);taken=[]
        for j in np.argsort(-a,kind='stable'):
            if a[j]<=t:break
            l,u,w0=r['ops'][j]
            if any(l<q and p0<u for p0,q,_ in taken):continue
            taken.append((l,u,w0))
        for l,u,w0 in sorted(taken,reverse=True):s=s[:l]+w0+s[u:]
        return norm(s)
    pred={k:{} for k in ['baseline','nested',*policies]};choices={}
    for r in rows:pred['baseline'][r['id']]=r['base']
    for g in sorted({r['group'] for r in rows}):
        train=[r for r in rows if r['group']!=g];test=[r for r in rows if r['group']==g];sel={}
        for k in policies:
            e,_,t=min((sum(L.distance(refs[r['id']],predict(r,k,t)) for r in train),-t,t) for t in th);sel[k]=(e,t)
            for r in test:pred[k][r['id']]=predict(r,k,t)
        k=min(sel,key=lambda k:sel[k][0]);choices[g]={'policies':sel,'nested':k}
        for r in test:pred['nested'][r['id']]=pred[k][r['id']]
    n=sum(len(refs[r['id']]) for r in rows);nw=sum(len(refs[r['id']].split()) for r in rows);metrics={}
    for k,ps in pred.items():
        e=sum(L.distance(refs[i],p) for i,p in ps.items());we=sum(L.distance(refs[i].split(),p.split()) for i,p in ps.items());metrics[k]=dict(errors=e,CER=e/n,word_errors=we,WER=we/nw)
    model=models[c];np.savez_compressed(out/'word_visual_weights.npz',mean=sc.mean_,scale=sc.scale_,coef=model.coef_,intercept=model.intercept_)
    report=dict(fit_words=len(y),fit_marked=int(y.sum()),inner_words=len(yi),inner_marked=int(yi.sum()),inner_metrics=inner_metrics,selected_C=c,dev_word_crops=len(dev),candidates=sum(len(r['ss']) for r in rows),metrics=metrics,choices=choices,scope='Fit-only image classifier; inner crop AP selects regularization. Dev policy thresholds selected on other groups, prior baseline exposed. No independent final test.')
    (out/'word_visual_report.json').write_text(json.dumps(report,indent=2));(out/'word_visual_predictions.json').write_text(json.dumps(pred,ensure_ascii=False,indent=2));print(json.dumps(report),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.root,a.out)

"""CPU visual nearest-neighbor retrieval with optional same-manuscript pseudo-labels."""
import argparse,collections as C,json,math,re,sys
from pathlib import Path
import cv2,numpy as np,torch
from sklearn.preprocessing import normalize
from rapidfuzz.distance import Levenshtein as L
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'v159'))
from marks import norm,strip,read,load,score

def descriptor(images):
    hog=cv2.HOGDescriptor((96,48),(16,16),(8,8),(8,8),9)
    H=[];P=[]
    for im in images:
        x=255-im.astype(np.uint8)
        H.append(hog.compute(x).ravel())
        P.append(cv2.resize(x,(24,12),interpolation=cv2.INTER_AREA).ravel().astype(float))
    return np.column_stack([normalize(np.array(H)),normalize(np.array(P))])/np.sqrt(2)

def run(root,out):
    torch.set_num_threads(2);cv2.setNumThreads(1)
    d=root/'MAKHZAN_v141/data'; fit=read(root/'v126/expanded.json'); words=read(root/'v125/words.json');inner=[r for r in words if r['split']=='inner']; dev=[r for r in words if r['split']=='dev100']; assert not {r['group'] for r in fit}&{r['group'] for r in inner+dev}
    X=descriptor(np.load(root/'v126/expanded.npz')['x']); z=np.load(root/'v124/patches.npz')['word'][:,0]; I=descriptor(z[[r['patch'] for r in inner]]);D=descriptor(z[[r['patch'] for r in dev]])
    labels=np.array([norm(r['word']) for r in fit]);nast=np.array([r['script']=='nastaliq' for r in fit]); simI=I@X.T; simD=D@X.T; simDD=D@D.T
    def knn(s,mask):
        ids=np.flatnonzero(mask);return ids[np.argsort(-s[ids],kind='stable')[:30]]
    def votes(s,inds,labs):
        ret=C.defaultdict(float)
        for k in inds:ret[labs[k]]+=math.exp(20*(s[k]-s[inds[0]]))
        return ret
    inner_acc={}
    for typ,mask in [('all',np.ones(len(fit),bool)),('nastaliq',nast)]:
        pred=[max(votes(s,knn(s,mask),labels),key=votes(s,knn(s,mask),labels).get) for s in simI]
        inner_acc[typ]={'accuracy':sum(p==norm(r['word']) for p,r in zip(pred,inner))/len(inner),'CER':sum(L.distance(p,norm(r['word'])) for p,r in zip(pred,inner))/sum(len(norm(r['word'])) for r in inner)}
    base=read(root/'v159/word_visual_predictions.json')['lexical']; anchor={r['id']:norm(r['pred']['shape_joint_fixed']) for r in read(root/'v122/predictions.json')}; groups={r['id']:r['group'] for r in read(root/'v150/exact_predictions.json')}; lookup={(r['id'],r['start']):j for j,r in enumerate(dev)}; pseudo={}; maps={}
    for i,a in base.items():
        aw=list(re.finditer(r'\S+',a)); bw=list(re.finditer(r'\S+',anchor[i])); mp={}
        for o in L.opcodes([strip(m.group()) for m in aw],[strip(m.group()) for m in bw]):
            if o.tag=='equal':
                for j,k in zip(range(o.src_start,o.src_end),range(o.dest_start,o.dest_end)):
                    b=lookup.get((i,bw[k].start()))
                    if b is not None:mp[j]=b;pseudo[b]=aw[j].group()
        maps[i]=mp
    pl=np.array([pseudo.get(j,'') for j in range(len(dev))]); codec={v:int(k) for k,v in read(root/'base/v33/codec.json').items() if int(k)};freq=C.Counter(); bi=C.Counter()
    for r in load(d/'fit_references.jsonl'):
        w=norm(r['reference']).split();freq.update(w);bi.update(zip(['^']+w,w+['$']))
    rows=[]
    for i,a in base.items():
        spans=list(re.finditer(r'\S+',a));ws=[m.group() for m in spans];ops=[];ss=[];ff=[]
        for j,b in maps[i].items():
            w=ws[j];s=simD[b]; u=simDD[b]; same=np.array([bool(pl[k]) and r['group']==groups[i] and r['id']!=i for k,r in enumerate(dev)]); ids=[knn(s,np.ones(len(fit),bool)),knn(s,nast),knn(u,same)]; vv=[votes(s,ids[0],labels),votes(s,ids[1],labels),votes(u,ids[2],pl)]; candidates=set().union(*vv);prev=ws[j-1] if j else '^';nex=ws[j+1] if j+1<len(ws) else '$'
            for v in sorted(candidates):
                if v==w or not v or L.distance(v,w)>2 or strip(v)==strip(w):continue
                # Support relative to current word, plus absolute nearest-match similarity.
                vals=[]
                for k,vo in enumerate(vv):
                    q=ids[k]; labs=pl if k==2 else labels; sc=u if k==2 else s
                    vals.extend([math.log((vo[v]+.1)/(vo[w]+.1)),max((sc[h] for h in q if labs[h]==v),default=0)])
                l,e=spans[j].span();ops.append((l,e,v));ss.append(norm(a[:l]+v+a[e:]));ff.append([*vals,math.log((freq[v]+.25)/(freq[w]+.25)),math.log((bi[prev,v]+.25)/(bi[prev,w]+.25))+math.log((bi[v,nex]+.25)/(bi[w,nex]+.25)),L.distance(w,v)])
        p=torch.load(root/'base/v112/posteriors'/f'{i}.pt',weights_only=True);p0=torch.load(root/'base/v59/posteriors'/f'{i}.pt',weights_only=True)[0]; vals=[]
        for lp in [p0,p['persian'],p['arabic']]:
            q=score(lp,[a]+ss,codec);vals.append(q[1:]-q[0])
        f=np.column_stack([np.asarray(ff).reshape(-1,9),np.nan_to_num(np.asarray(vals).T,nan=-30,posinf=-30,neginf=-30)]);rows.append(dict(id=i,group=groups[i],base=a,ops=ops,strings=ss,f=f))
    refs={r['id']:norm(r['reference']) for r in load(d/'dev100_references.jsonl')}; policies=[(mode,v,l) for mode in ['all','nastaliq','same','joint'] for v in [0,.5,1] for l in [0,.25,.5]]; ts=[0,.5,1,2,3,4,6,8,1e9]
    def predict(r,k,t):
        mode,v,l=k;f=r['f'];a=r['base'];col={'all':0,'nastaliq':2,'same':4}.get(mode); ret=f[:,[0,2,4]].mean(1) if col is None else f[:,col];sim=f[:,[1,3,5]].max(1) if col is None else f[:,col+1]; val=ret+v*f[:,9:].mean(1)+l*(f[:,6]+.25*f[:,7]);taken=[]
        for j in np.argsort(-val,kind='stable'):
            if val[j]<=t:break
            if sim[j]<.5:continue
            p,q,w=r['ops'][j]
            if any(p<u and l<q for l,u,_ in taken):continue
            taken.append((p,q,w))
        for p,q,w in sorted(taken,reverse=True):a=a[:p]+w+a[q:]
        return norm(a)
    ps={'baseline':base,'nested':{},**{str(k):{} for k in policies}};choices={}
    for g in sorted(set(groups.values())):
        tr=[r for r in rows if r['group']!=g];te=[r for r in rows if r['group']==g];sel={}
        for k in policies:
            e,_,t=min((sum(L.distance(refs[r['id']],predict(r,k,t)) for r in tr),-t,t) for t in ts);sel[k]=(e,t)
            for r in te:ps[str(k)][r['id']]=predict(r,k,t)
        k=min(sel,key=lambda k:sel[k][0]);choices[g]={'family':str(k),'threshold':sel[k][1]}
        for r in te:ps['nested'][r['id']]=ps[str(k)][r['id']]
    n=sum(len(refs[i]) for i in base);nw=sum(len(refs[i].split()) for i in base);met={}
    for k,p in ps.items():
        diff=[L.distance(refs[i],s)-L.distance(refs[i],base[i]) for i,s in p.items()];e=sum(L.distance(refs[i],s) for i,s in p.items());w=sum(L.distance(refs[i].split(),s.split()) for i,s in p.items());met[k]=dict(errors=e,CER=e/n,word_errors=w,WER=w/nw,improved=sum(x<0 for x in diff),worse=sum(x>0 for x in diff))
    report=dict(lines=len(rows),chars=n,words=nw,fit_crops=len(fit),inner_crops=len(inner),mapped_crops=len(pseudo),inner_retrieval=inner_acc,candidates=sum(len(r['ops']) for r in rows),beneficial=sum(L.distance(refs[r['id']],s)<L.distance(refs[r['id']],r['base']) for r in rows for s in r['strings']),families=len(policies),metrics=met,choices=choices,scope='Repeated development; same-manuscript mode transductive using OCR pseudo-labels from other lines, no reference labels in retrieval. No independent test; no fresh main network inference.')
    out.mkdir(exist_ok=True,parents=True);(out/'report.json').write_text(json.dumps(report,indent=2));(out/'predictions.json').write_text(json.dumps(ps,ensure_ascii=False,indent=2));print({k:v for k,v in report.items() if k not in ('metrics','choices')});print(sorted((v['errors'],k,v['word_errors']) for k,v in met.items())[:10]);print('nested',met['nested'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.root,a.out)

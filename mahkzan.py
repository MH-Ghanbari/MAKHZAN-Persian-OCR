"""Historical Persian OCR correction using local visual models."""

import argparse
import collections as C
import json
import math
import random
import re
import time
import unicodedata as U
from pathlib import Path

import cv2
import joblib
import numpy as np
import torch
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein as L
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F


def norm(s):
    """Normalize Unicode and whitespace without removing diacritics."""
    return ' '.join(U.normalize('NFC', s).translate(str.maketrans('يكى', 'یکی')).split())


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def load(p):
    return [json.loads(s) for s in p.read_text(encoding='utf-8').splitlines() if s.strip()]


def dump(p, x):
    p.write_text(json.dumps(x, ensure_ascii=False, indent=2), encoding='utf-8')


def write(p, x):
    p.write_text(json.dumps(x, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')



# Local character classifiers

def clusters(s):
    a=[]
    pos=[]
    for i,c in enumerate(s):
        if U.combining(c) and a and not a[-1].isspace():
            a[-1]+=c
        else:
            a.append(c)
            pos.append(i)
    return a,pos

def features(x,w):
    h=cv2.HOGDescriptor((48,48),(16,16),(8,8),(8,8),9)
    out=[]
    for a,b in zip(x,w):
        a=255-a
        ink=255-b[0]
        ix=np.flatnonzero(b[1].max(0))
        center=int(ix.mean()) if len(ix) else 48
        small=np.zeros((4,4))
        n,_,stats,cent=cv2.connectedComponentsWithStats((a>110).astype(np.uint8))
        for v,(cx,cy) in zip(stats[1:],cent[1:]):
            if v[4]<65:
                small[min(3,int(cy/12)),min(3,int(cx/12))]+=1
        local=ink[:,max(0,center-12):min(96,center+13)]
        out.append(np.r_[h.compute(a).ravel(),cv2.resize(a,(12,12),interpolation=cv2.INTER_AREA).ravel()/255,cv2.resize(ink,(24,12),interpolation=cv2.INTER_AREA).ravel()/255,a.mean(1)/255,a.mean(0)/255,local.mean(1)/255,small.ravel(),center/96,len(ix)/96])
    return np.array(out,dtype=np.float32)

def train_local(root,out):
    cv2.setNumThreads(1)
    out.mkdir(exist_ok=True,parents=True)
    d=root/'MAKHZAN_v141/data'
    r=read(root/'v124/patches.json')
    z=np.load(root/'v124/patches.npz')
    X=features(z['x'],z['word'])
    refs={s:{x['id']:norm(x['reference']) for x in load(d/f'{s}_references.jsonl')} for s in ['fit','inner']}
    anchors={x['id']:norm(x['pred']['shape_joint_fixed']) for x in read(root/'v122/predictions.json')}
    refs['dev100']=anchors
    groups={s:{x['group'] for x in r if x['split']==s} for s in refs}
    assert not groups['fit']&groups['inner'] and not groups['fit']&groups['dev100'] and not groups['inner']&groups['dev100']
    fit,inner,dev=[np.array([i for i,x in enumerate(r) if x['split']==s]) for s in ['fit','inner','dev100']]
    chars=np.array([x['char'] for x in r])
    fam=np.array([x['family'] for x in r])
    marks=[]
    for x in r:
        t=refs[x['split']][x['id']]
        i=x['pos']
        assert t[i]==x['char']
        j=i+1
        while j<len(t) and U.combining(t[j]):
            j+=1
        marks.append(t[i+1:j])
    marks=np.array(marks)
    sc=StandardScaler().fit(X[fit])
    Z=np.clip(sc.transform(X),-8,8)
    print('features',X.shape,'fit/inner/dev',len(fit),len(inner),len(dev),flush=True)
    models={}
    post={}
    ctc={}
    for g in sorted(set(fam)):
        tr=fit[fam[fit]==g]
        ii=np.flatnonzero(fam==g)
        model=LogisticRegression(C=.025,max_iter=220).fit(Z[tr],chars[tr])
        models[int(g)]=model
        alphabet=list(model.classes_)
        a=model.predict_log_proba(Z[ii])
        b=np.log([[max(r[i]['ctc_family'].get(c,0),1e-8) for c in alphabet] for i in ii])
        for k,i in enumerate(ii):
            post[int(i)]=(alphabet,a[k])
            ctc[int(i)]=b[k]
    print('letter models fitted',flush=True)
    def probs(i,w):
        a,p=post[i]
        return a,ctc[i]+w*p
    grid=[]
    for w in [.25,.5,1,2]:
        for th in [0,.5,1,2,3,5,1e9]:
            e=ch=0
            for i in inner:
                a,p=probs(int(i),w)
                old=int(ctc[int(i)].argmax())
                k=int(p.argmax())
                k=k if p[k]-p[old]>th else old
                e+=a[k]!=chars[i]
                ch+=k!=old
            grid.append(dict(weight=w,threshold=th,errors=int(e),changes=int(ch)))
    choice=min(grid,key=lambda v:(v['errors'],v['changes'],-v['threshold']))
    initial=sum(post[int(i)][0][int(ctc[int(i)].argmax())]!=chars[i] for i in inner)
    print('inner letter',initial,choice,flush=True)
    y=(marks!='').astype(int)
    mgrid=[]
    mm={}
    for c in [.001,.01,.05]:
        model=LogisticRegression(C=c,max_iter=300).fit(Z[fit],y[fit])
        mm[c]=model
        mgrid.append(dict(C=c,AP=float(average_precision_score(y[inner],model.predict_proba(Z[inner])[:,1]))))
    c=max(mgrid,key=lambda v:v['AP'])['C']
    mp=mm[c].predict_proba(Z)[:,1]
    counts=C.Counter(marks[fit[y[fit]==1]])
    per=C.defaultdict(C.Counter)
    for i in fit[y[fit]==1]:
        per[chars[i]][marks[i]]+=1
    def marktype(c):
        return max(sorted(counts),key=lambda k:per[c][k]+.25*counts[k])
    mg=[]
    for th in [.01,.02,.03,.05,.075,.1,.15,.2,.3,.5,1.1]:
        p=[marktype(chars[i]) if mp[i]>th else '' for i in inner]
        mg.append(dict(threshold=th,errors=sum(L.distance(s,marks[i]) for i,s in zip(inner,p)),changes=sum(bool(s) for s in p)))
    mc=min(mg,key=lambda v:(v['errors'],v['changes'],-v['threshold']))
    print('inner marks',int(y[inner].sum()),mgrid,mc,flush=True)
    joblib.dump(dict(scaler=sc,letter_models=models,mark_model=mm[c],letter_policy=choice,mark_policy=mc,mark_counts=dict(counts),mark_by_char=dict(per)),out/'model.joblib',compress=3)
    baseline=read(root/'v159/word_visual_predictions.json')['lexical']
    lookup={(r[i]['id'],r[i]['pos']):int(i) for i in dev}
    preds={k:{} for k in ['baseline','letters','marks','joint']}
    mapped=0
    for id,s in baseline.items():
        a,apos=clusters(s)
        b,bpos=clusters(anchors[id])
        mapping={}
        for op in L.opcodes([x[0] for x in a],[x[0] for x in b]):
            if op.tag=='equal':
                for j,k in zip(range(op.src_start,op.src_end),range(op.dest_start,op.dest_end)):
                    q=lookup.get((id,bpos[k]))
                    if q is not None:
                        mapping[j]=q
        mapped+=len(mapping)
        aa=a.copy()
        bb=a.copy()
        cc=a.copy()
        for j,i in mapping.items():
            alphabet,p=probs(i,choice['weight'])
            old=a[j][0]
            if old not in alphabet:
                continue
            k=int(p.argmax())
            letter=alphabet[k] if p[k]-p[alphabet.index(old)]>choice['threshold'] else old
            mark=a[j][1:]
            newmark=marktype(old) if not mark and mp[i]>mc['threshold'] else mark
            aa[j]=letter+mark
            bb[j]=old+newmark
            cc[j]=letter+newmark
        for k,p in [('baseline',s),('letters',''.join(aa)),('marks',''.join(bb)),('joint',''.join(cc))]:
            preds[k][id]=norm(p)
    dump(out/'predictions.json',preds) # frozen predictions before reading dev labels
    ref={x['id']:norm(x['reference']) for x in load(d/'dev100_references.jsonl') if x['id'] in baseline}
    assert set(ref)==set(baseline)
    n=sum(map(len,ref.values()))
    nw=sum(len(x.split()) for x in ref.values())
    metrics={}
    for k,p in preds.items():
        e=sum(L.distance(ref[i],s) for i,s in p.items())
        we=sum(L.distance(ref[i].split(),s.split()) for i,s in p.items())
        metrics[k]=dict(errors=e,CER=e/n,word_errors=we,WER=we/nw,changed_lines=sum(s!=baseline[i] for i,s in p.items()))
    rep=dict(scope='Fit-only training; inner policy selection on true-character-aligned patches (optimistic proxy); fresh classifier inference on cached image crops, not fresh full-line OCR; repeatedly exposed dev; no independent test.',fit_patches=len(fit),inner_patches=len(inner),dev_patches=len(dev),mapped_patches=mapped,fit_marked=int(y[fit].sum()),inner_marked=int(y[inner].sum()),inner_letter_initial_errors=int(initial),letter_policy=choice,mark_models=mgrid,mark_policy=mc,reference_chars=n,reference_words=nw,metrics=metrics)
    dump(out/'report.json',rep)
    print(json.dumps(rep,indent=2),flush=True)


# Conservative character correction

def correct_local(root,out):
    d=root/'MAKHZAN_v141/data'
    r=read(root/'v124/patches.json')
    z=np.load(root/'v124/patches.npz')
    x=features(z['x'],z['word'])
    m=joblib.load(out/'model.joblib')
    z=np.clip(m['scaler'].transform(x),-8,8)
    fam=np.array([v['family'] for v in r])
    probs={}
    for f,model in m['letter_models'].items():
        ii=np.flatnonzero(fam==f)
        a=list(model.classes_)
        p=model.predict_log_proba(z[ii])
        for i,s in zip(ii,p):
            probs[int(i)]=(a,s,np.log([max(r[i]['ctc_family'].get(c,0),1e-8) for c in a]))
    fit=load(d/'fit_references.jsonl')
    freq=C.Counter(w for x in fit for w in norm(x['reference']).split())
    inner={x['id']:norm(x['reference']) for x in load(d/'inner_references.jsonl')}
    anchors={x['id']:norm(x['pred']['shape_joint_fixed']) for x in read(root/'v122/predictions.json')}
    base=read(root/'v159/word_visual_predictions.json')['lexical']
    look={(x['split'],x['id'],x['pos']):i for i,x in enumerate(r)}
    def mapping(s,t,id,split):
        a,ap=clusters(s)
        b,bp=clusters(t)
        mp={}
        for o in L.opcodes([v[0] for v in a],[v[0] for v in b]):
            if o.tag=='equal' or (o.tag=='replace' and o.src_end-o.src_start==o.dest_end-o.dest_start):
                for j,k in zip(range(o.src_start,o.src_end),range(o.dest_start,o.dest_end)):
                    i=look.get((split,id,bp[k]))
                    if i is not None and a[j][0] in probs[i][0]:
                        mp[j]=i
        return a,mp
    def candidates(a,mp):
        # Candidate features computed for a fixed anchor. Only observed local image evidence and fit lexicon.
        ret=[]
        for j,i in mp.items():
            old=a[j][0]
            alphabet,vis,ctc=probs[i]
            k=alphabet.index(old)
            l=j
            u=j+1
            while l and not a[l-1].isspace():
                l-=1
            while u<len(a) and not a[u].isspace():
                u+=1
            w=''.join(a[l:u])
            for q,c in enumerate(alphabet):
                if c==old:
                    continue
                v=''.join(a[l:j])+c+a[j][1:]+''.join(a[j+1:u])
                vr=float(vis[q]-vis[k])
                cr=float(ctc[q]-ctc[k])
                lex=math.log((freq[v]+.25)/(freq[w]+.25))
                ret.append((j,c,vr,cr,lex,freq[v],l,u))
        return ret
    def predict(a,cands,p):
        vth,cth,lth,require=p
        changed=set()
        b=a.copy()
        for j,c,v,q,l,f,start,end in sorted(cands,key=lambda x:-(x[2]+.25*x[3]+x[4])):
            if v<=vth or q<=cth or l<=lth or (require and not f) or any(t in changed for t in range(start,end)):
                continue
            b[j]=c+a[j][1:]
            changed.update(range(start,end))
        return norm(''.join(b))
    # Simulate stronger anchors than raw CTC by randomly retaining correct glyphs. Actual local
    # misclassification candidates, not random characters. The same seeds/policies are fixed here.
    rng=random.Random(172)
    data=[]
    for rate in [.3,.5,.7]:
        for trial in range(5):
            for id,t in inner.items():
                a,mp=mapping(t,t,id,'inner')
                b=a.copy()
                for j,i in mp.items():
                    al,v,q=probs[i]
                    c=al[int(q.argmax())]
                    if c!=a[j][0] and rng.random()<rate:
                        b[j]=c+a[j][1:]
                data.append((t,b,candidates(b,mp)))
    policies=[(v,c,l,f) for v in [0,1,2,3,4,6] for c in [-4,0,1,2] for l in [0,1,2] for f in [True]]+[(1e9,0,0,True)]
    baseline=sum(L.distance(t,''.join(a)) for t,a,_ in data)
    grid=[]
    for p in policies:
        e=sum(L.distance(t,predict(a,c,p)) for t,a,c in data)
        ch=sum(predict(a,c,p)!=norm(''.join(a)) for t,a,c in data)
        grid.append((e,ch,p))
    e,ch,policy=min(grid,key=lambda x:(x[0],x[1],-x[2][0]))
    print('inner synthetic',len(data),baseline,e,ch,policy,flush=True)
    pred={}
    for id,s in base.items():
        a,mp=mapping(s,anchors[id],id,'dev100')
        pred[id]=predict(a,candidates(a,mp),policy)
    dump(out/'conservative_predictions.json',pred)
    refs={x['id']:norm(x['reference']) for x in load(d/'dev100_references.jsonl') if x['id'] in base}
    n=sum(map(len,refs.values()))
    nw=sum(len(x.split()) for x in refs.values())
    metrics={}
    for k,ps in [('baseline',base),('conservative',pred)]:
        errs=sum(L.distance(refs[i],s) for i,s in ps.items())
        we=sum(L.distance(refs[i].split(),s.split()) for i,s in ps.items())
        metrics[k]=dict(errors=errs,CER=errs/n,word_errors=we,WER=we/nw,changed_lines=sum(s!=base[i] for i,s in ps.items()))
    rep=dict(scope='Fit-only visual model and lexicon; simulated inner high-quality anchors using actual CTC confusions; fixed policy before dev scoring; cached visual crops, not standalone OCR; no independent test.',inner_instances=len(data),inner_baseline_errors=baseline,inner_selected_errors=e,inner_changed_lines=ch,policy=dict(zip(['visual_margin','local_ctc_margin','lexical_log_ratio','attested'],policy)),policies=len(policies),metrics=metrics)
    dump(out/'conservative_report.json',rep)
    print(json.dumps(rep,indent=2))


# Spatial-attention word recognizer

PAD,BOS,EOS,UNK=0,1,2,3
class OCR(nn.Module):
    def __init__(self,n):
        super().__init__()
        d=48
        self.cnn=nn.Sequential(nn.Conv2d(1,16,3,2,1),nn.BatchNorm2d(16),nn.GELU(),nn.Conv2d(16,32,3,2,1),nn.BatchNorm2d(32),nn.GELU(),nn.Conv2d(32,d,3,2,1),nn.BatchNorm2d(d),nn.GELU(),nn.Conv2d(d,d,3,1,1),nn.BatchNorm2d(d),nn.GELU())
        self.pos=nn.Parameter(torch.randn(1,72,d)*.05)
        self.emb=nn.Embedding(n,d,padding_idx=PAD)
        self.tp=nn.Parameter(torch.randn(1,18,d)*.05)
        self.dec=nn.TransformerDecoder(nn.TransformerDecoderLayer(d,4,96,.1,batch_first=True,norm_first=True),1,norm=nn.LayerNorm(d))
        self.out=nn.Linear(d,n)
        self.length=nn.Sequential(nn.Linear(d*2,48),nn.GELU(),nn.Linear(48,17))
    def encode(self,x):
        h=self.cnn(x).flatten(2).transpose(1,2)
        length=self.length(torch.cat([h.mean(1),h.max(1).values],1))
        return h+self.pos,length
    def decode(self,h,t):
        e=self.emb(t)+self.tp[:,:t.shape[1]]
        mask=torch.triu(torch.ones(t.shape[1],t.shape[1],dtype=torch.bool,device=t.device),1)
        return self.out(self.dec(e,h,tgt_mask=mask,tgt_key_padding_mask=t.eq(PAD)))
    def forward(self,x,t):
        h,l=self.encode(x)
        return self.decode(h,t),l

def tokens(words,vocab):
    return torch.tensor([([BOS]+[vocab.get(c,UNK) for c in w[:16]]+[EOS]+[PAD]*17)[:18] for w in words],dtype=torch.long)
def data(root):
    fit=read(root/'v126/expanded.json')
    x=np.load(root/'v126/expanded.npz')['x']
    r=read(root/'v125/words.json')
    z=np.load(root/'v124/patches.npz')['word'][:,0]
    inner=[a for a in r if a['split']=='inner']
    dev=[a for a in r if a['split']=='dev100']
    assert not {a['group'] for a in fit}&{a['group'] for a in inner+dev} and not {a['group'] for a in inner}&{a['group'] for a in dev}
    return fit,inner,dev,*[1-torch.from_numpy(a.copy()).float()[:,None]/255 for a in [x,z[[a['patch'] for a in inner]],z[[a['patch'] for a in dev]]]]
@torch.inference_mode()
def greedy(m,x,vocab):
    m.eval()
    inv={v:k for k,v in vocab.items()}
    ret=[]
    for b in x.split(64):
        h,_=m.encode(b)
        t=torch.full((len(b),1),BOS)
        done=torch.zeros(len(b),dtype=torch.bool)
        for _ in range(17):
            p=m.decode(h,t)[:,-1]
            p[:,[PAD,BOS,UNK]]=-1e9
            k=p.argmax(1)
            k=torch.where(done,torch.full_like(k,EOS),k)
            t=torch.cat([t,k[:,None]],1)
            done|=k.eq(EOS)
            if done.all():
                break
        for row in t[:,1:].tolist():
            ret.append(''.join(inv.get(k,'') for k in (row[:row.index(EOS)] if EOS in row else row)))
    return ret
@torch.inference_mode()
def scores(m,h,words,vocab):
    t=tokens(words,vocab)
    p=m.decode(h,t[:,:-1]).log_softmax(-1)
    y=t[:,1:]
    return (p.gather(-1,y[:,:,None]).squeeze(-1)*y.ne(PAD)).sum(1).numpy()
@torch.inference_mode()
def evaluate(m,x,words,vocab,neg):
    m.eval()
    loss=[]
    length=[]
    pair=[]
    deletion=[]
    shuffle=[]
    for i in range(0,len(words),64):
        j=min(i+64,len(words))
        h,l=m.encode(x[i:j])
        w=words[i:j]
        t=tokens(w,vocab)
        p=m.decode(h,t[:,:-1])
        y=t[:,1:]
        loss.append((float(F.cross_entropy(p.flatten(0,1),y.flatten(),ignore_index=PAD,reduction='sum')),int(y.ne(PAD).sum())))
        length.extend((l.argmax(1)==torch.tensor(list(map(len,w))).clamp(max=16)).tolist())
        a=scores(m,h,w,vocab)
        b=scores(m,h.roll(1,0),w,vocab)
        shuffle.extend((a>b).tolist())
        for k in range(5):
            alt=[n[k] for n in neg[i:j]]
            q=scores(m,h,alt,vocab)
            pair.extend(((a>q)+.5*(a==q)).tolist())
            deletion.extend(float((a[z]>q[z])+.5*(a[z]==q[z])) for z,v in enumerate(alt) if len(v)<len(w[z]))
    return dict(nll=sum(a for a,b in loss)/sum(b for a,b in loss),length_accuracy=float(np.mean(length)),pair_accuracy=float(np.mean(pair)),deletion_pair_accuracy=float(np.mean(deletion)),image_shuffle_accuracy=float(np.mean(shuffle)),pairs=len(pair),deletion_pairs=len(deletion))
def train_attention(root,out,epochs):
    torch.set_num_threads(3)
    torch.manual_seed(173)
    rng=np.random.default_rng(173)
    out.mkdir(exist_ok=True,parents=True)
    fit,inner,dev,x,xi,xd=data(root)
    words=[norm(r['word']) for r in fit]
    iw=[norm(r['word']) for r in inner]
    vocab={c:i+4 for i,c in enumerate(sorted(set(''.join(words))))}
    m=OCR(len(vocab)+4)
    opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.0002)
    y=tokens(words,vocab)
    neg=read(root/'v125/inner_negatives.json')
    assert len(neg)==len(iw)
    best=math.inf
    hist=[]
    t0=time.monotonic()
    print('fit',len(fit),'inner',len(inner),'params',sum(p.numel() for p in m.parameters()),flush=True)
    for ep in range(1,epochs+1):
        m.train()
        losses=[]
        opt.param_groups[0]['lr']=.002 if ep<=6 else .001 if ep<=10 else .0005
        for ii in np.array_split(rng.permutation(len(x)),math.ceil(len(x)/96)):
            a=x[ii]
            b=len(a)
            theta=torch.zeros(b,2,3)
            theta[:,0,0]=1+(torch.rand(b)-.5)*.10
            theta[:,1,1]=1+(torch.rand(b)-.5)*.12
            theta[:,0,2]=(torch.rand(b)-.5)*.08
            theta[:,1,2]=(torch.rand(b)-.5)*.10
            theta[:,1,0]=(torch.rand(b)-.5)*.10
            a=F.grid_sample(a,F.affine_grid(theta,a.shape,align_corners=False),align_corners=False)
            a=(a*(.85+.3*torch.rand(b,1,1,1))+torch.randn_like(a)*.008).clamp(0,1)
            t=y[ii]
            p,l=m(a,t[:,:-1])
            target=t[:,1:]
            loss=F.cross_entropy(p.flatten(0,1),target.flatten(),ignore_index=PAD,label_smoothing=.03)+.25*F.cross_entropy(l,target.ne(PAD).sum(1)-1)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(),2)
            opt.step()
            losses.append(float(loss.detach()))
        met=evaluate(m,xi,iw,vocab,neg)
        hist.append(dict(epoch=ep,train_loss=float(np.mean(losses)),**met))
        print(hist[-1],round(time.monotonic()-t0,1),flush=True)
        if met['nll']<best:
            best=met['nll']
            torch.save(dict(state=m.state_dict(),vocab=vocab,epoch=ep),out/'model.pt')
        write(out/'training.json',dict(fit=len(fit),inner=len(inner),parameters=sum(p.numel() for p in m.parameters()),history=hist))
    ck=torch.load(out/'model.pt',weights_only=True)
    m.load_state_dict(ck['state'])
    pred=greedy(m,xi,vocab)
    err=sum(L.distance(a,b) for a,b in zip(iw,pred))
    n=sum(map(len,iw))
    rep=dict(epoch=ck['epoch'],inner_char_errors=err,inner_chars=n,inner_CER=err/n,inner_exact=sum(a==b for a,b in zip(iw,pred)),inner_words=len(iw),**evaluate(m,xi,iw,vocab,neg),seconds=time.monotonic()-t0)
    write(out/'visual_report.json',rep)
    write(out/'inner_greedy.json',pred)
    print('selected',rep,flush=True)


# Deletion-aware fine-tuning

def refine_attention(root,out,epochs):
    torch.set_num_threads(3)
    torch.manual_seed(174)
    rng=np.random.default_rng(174)
    out.mkdir(exist_ok=True,parents=True)
    fit,inner,dev,x,xi,xd=data(root)
    words=[norm(r['word']) for r in fit]
    iw=[norm(r['word']) for r in inner]
    ck=torch.load(out.parent/'model.pt',weights_only=True)
    vocab=ck['vocab']
    m=OCR(len(vocab)+4)
    m.load_state_dict(ck['state'])
    opt=torch.optim.AdamW(m.parameters(),lr=.0008,weight_decay=.0002)
    y=tokens(words,vocab)
    neg=read(root/'v125/inner_negatives.json')
    best=-1.
    hist=[]
    t0=time.monotonic()
    for ep in range(1,epochs+1):
        m.train()
        losses=[]
        for ii in np.array_split(rng.permutation(len(x)),math.ceil(len(x)/96)):
            a=x[ii]
            b=len(a)
            theta=torch.zeros(b,2,3)
            theta[:,0,0]=1+(torch.rand(b)-.5)*.10
            theta[:,1,1]=1+(torch.rand(b)-.5)*.12
            theta[:,0,2]=(torch.rand(b)-.5)*.08
            theta[:,1,2]=(torch.rand(b)-.5)*.10
            theta[:,1,0]=(torch.rand(b)-.5)*.10
            a=F.grid_sample(a,F.affine_grid(theta,a.shape,align_corners=False),align_corners=False)
            a=(a*(.85+.3*torch.rand(b,1,1,1))+torch.randn_like(a)*.008).clamp(0,1)
            w=[words[i] for i in ii]
            bad=[]
            for i,s in zip(ii,w):
                z=fit[i]['wrong']
                z=norm(z) if z else ''
                j=int(rng.integers(len(s)))
                if not z or z==s or rng.random()<.5:
                    z=s[:j]+s[j+1:] if len(s)>1 else s+'ا'
                bad.append(z)
            h,l=m.encode(a)
            t=y[ii]
            v=tokens(bad,vocab)
            p=m.decode(h,t[:,:-1])
            q=m.decode(h,v[:,:-1])
            t=t[:,1:]
            v=v[:,1:]
            score=lambda p,t:(p.log_softmax(-1).gather(-1,t[:,:,None]).squeeze(-1)*t.ne(PAD)).sum(1)/t.ne(PAD).sum(1).clamp(min=1)
            loss=F.cross_entropy(p.flatten(0,1),t.flatten(),ignore_index=PAD,label_smoothing=.03)+.25*F.cross_entropy(l,t.ne(PAD).sum(1)-1)+.5*F.softplus((score(q,v)-score(p,t))*3).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(),2)
            opt.step()
            losses.append(float(loss.detach()))
        met=evaluate(m,xi,iw,vocab,neg)
        hist.append(dict(epoch=ep,train_loss=float(np.mean(losses)),**met))
        print(hist[-1],round(time.monotonic()-t0,1),flush=True)
        obj=met['pair_accuracy']+.5*met['deletion_pair_accuracy']-.05*met['nll']
        if obj>best:
            best=obj
            torch.save(dict(state=m.state_dict(),vocab=vocab,epoch=ep),out/'model.pt')
        write(out/'training.json',dict(fit=len(fit),inner=len(inner),parameters=sum(p.numel() for p in m.parameters()),history=hist))
    ck=torch.load(out/'model.pt',weights_only=True)
    m.load_state_dict(ck['state'])
    pred=greedy(m,xi,vocab)
    err=sum(L.distance(a,b) for a,b in zip(iw,pred))
    n=sum(map(len,iw))
    rep=dict(epoch=ck['epoch'],inner_char_errors=err,inner_chars=n,inner_CER=err/n,inner_exact=sum(a==b for a,b in zip(iw,pred)),inner_words=len(iw),**evaluate(m,xi,iw,vocab,neg),seconds=time.monotonic()-t0)
    write(out/'visual_report.json',rep)
    write(out/'inner_greedy.json',pred)
    print('selected',rep,flush=True)


# Word candidate scoring and risk calibration

def correct_attention(root,out):
    torch.set_num_threads(3)
    fit,inner,dev,x,xi,xd=data(root)
    models=[]
    vocab=None
    for path in [out/'model.pt',out/'refined/model.pt']:
        ck=torch.load(path,weights_only=True)
        vocab=ck['vocab']
        m=OCR(len(vocab)+4)
        m.load_state_dict(ck['state'])
        m.eval()
        models.append(m)
    d=root/'MAKHZAN_v141/data'
    load=lambda p:[json.loads(s) for s in p.read_text().splitlines() if s.strip()]
    freq=C.Counter(w for r in load(d/'fit_references.jsonl') for w in norm(r['reference']).split())
    lex=sorted(w for w in freq if len(w)<=16 and all(c in vocab for c in w))
    anchors={r['id']:norm(r['pred']['shape_joint_fixed']) for r in read(root/'v122/predictions.json')}
    base=read(root/'v159/word_visual_predictions.json')['lexical']
    greed={r['id']:norm(r['text']) for r in read(root/'v127/features_locked.json') if r['split']=='inner'}
    iref={r['id']:norm(r['reference']) for r in load(d/'inner_references.jsonl')}
    strip=lambda s:''.join(c for c in s if not U.combining(c))
    def mapping(a,b):
        ret={}
        for op in L.opcodes([strip(v.group()) for v in a],[strip(v.group()) for v in b]):
            if op.tag in ('equal','replace') and op.src_end-op.src_start==op.dest_end-op.dest_start:
                for i,j in zip(range(op.src_start,op.src_end),range(op.dest_start,op.dest_end)):
                    if L.distance(a[i].group(),b[j].group())<=2:
                        ret[b[j].start()]=a[i]
        return ret
    def spans(s):
        return list(re.finditer(r'\S+',s))
    inner_map={i:mapping(spans(greed[i]),spans(t)) for i,t in iref.items()}
    dev_map={i:mapping(spans(t),spans(anchors[i])) for i,t in base.items()}
    cases=[]
    rng=np.random.default_rng(173)
    for j,r in enumerate(inner):
        t=norm(r['word'])
        w=inner_map[r['id']].get(r['start'])
        a=w.group() if w else t
        # Real aligned wrong anchors plus clean anchors; synthetic deletions only as a separate stress regime.
        cases.append(dict(split='clean',crop=j,word=t,truth=t,weight=1.0))
        if a!=t:
            cases.append(dict(split='real',crop=j,word=a,truth=t,weight=1.0))
        if len(t)>1:
            k=int(rng.integers(len(t)))
            a=t[:k]+t[k+1:]
            cases.append(dict(split='delete',crop=j,word=a,truth=t,weight=.25))
    inner_count=len(cases)
    for j,r in enumerate(dev):
        a=dev_map[r['id']].get(r['start'])
        if a is not None:
            cases.append(dict(split='dev',crop=j,word=a.group(),id=r['id'],start=a.start(),end=a.end()))
    # Freeze visual features for each crop, and a fit-only average image memory as a language control.
    with torch.inference_mode():
        enc=[]
        for m in models:
            hh,ll=zip(*(m.encode(b) for b in torch.cat([xi,xd]).split(64)))
            h=torch.cat(hh)
            l=torch.cat(ll).log_softmax(-1)
            prior=torch.cat([m.encode(b)[0] for b in x[::5].split(64)]).mean(0,keepdim=True)
            g=greedy(m,torch.cat([xi,xd]),vocab)
            enc.append((m,h,l,prior,g))
    def candidates(a,g):
        if not a or len(a)>16 or any(c not in vocab for c in a):
            return [a]
        hits=process.extract(a,lex,scorer=L.distance,score_cutoff=2,limit=None)
        hits=sorted(hits,key=lambda z:(z[1],-freq[z[0]],z[0]))
        one=[w for w,e,_ in hits if e==1]
        two=[w for w,e,_ in hits if e==2 and len(w)>len(a) and L.distance(a,w)==len(w)-len(a)]
        ws=[a]+one[:64]+two[:24]
        ws.extend(w for w in g if w and len(w)<=16 and L.distance(a,w)<=2 and all(c in vocab for c in w))
        return list(dict.fromkeys(ws))
    for r in cases:
        idx=r['crop']+(len(inner) if r['split']=='dev' else 0)
        r['idx']=idx
        r['options']=candidates(r['word'],[e[4][idx] for e in enc])
        r['offset']=0
    allw=[]
    allix=[]
    for r in cases:
        r['offset']=len(allw)
        allw.extend(r['options'])
        allix.extend([r['idx']]*len(r['options']))
    print('cases',C.Counter(r['split'] for r in cases),'candidates',len(allw),flush=True)
    ff=[]
    for m,h,l,prior,g in enc:
        a=[]
        b=[]
        for i in range(0,len(allw),256):
            w=allw[i:i+256]
            ii=allix[i:i+len(w)]
            a.extend(scores(m,h[ii],w,vocab))
            b.extend(scores(m,prior.expand(len(w),-1,-1),w,vocab))
        a=np.array(a)
        b=np.array(b)
        length=np.array([len(w) for w in allw])
        lens=l[allix,length.clip(0,16)].numpy()
        ff.append(np.column_stack([a,a/(length+1),a-b,lens]))
    for r in cases:
        n=len(r['options'])
        i=r['offset']
        a=r['word']
        q=np.column_stack([f[i:i+n]-f[i] for f in ff])
        q=np.column_stack([q,[math.log((freq[w]+.25)/(freq[a]+.25)) for w in r['options']],[L.distance(a,w) for w in r['options']]])
        r['f']=q
        r['insert']=np.array([len(w)>len(a) and L.distance(a,w)==len(w)-len(a) for w in r['options']])
        r['insert'][0]=True
        if r['split']!='dev':
            r['errors']=np.array([L.distance(r['truth'],w) for w in r['options']])
            r['base_err']=r['errors'][0]
    def values(r,k):
        model,mode,wl,wx,kind=k
        f=r['f']
        q=(f[:,:4]+f[:,4:8])/2 if model=='mean' else f[:,0:4] if model=='first' else f[:,4:8]
        v=q[:,mode]+wl*q[:,3]+wx*f[:,8]
        v=v.copy()
        v[0]=0
        if kind=='insertion':
            v[~r['insert']]=-1e9
        return v
    policies=[(m,mode,wl,wx,kind) for m in ['first','refined','mean'] for mode in [0,1,2] for wl in [0,.5,1] for wx in [0,.5,1] for kind in ['insertion','all']]
    ths=[0,.25,.5,1,2,3,4,6,8,1e9]
    ic=cases[:inner_count]
    dc=cases[inner_count:]
    weights=np.array([r['weight'] for r in ic])
    base_err=np.array([r['base_err'] for r in ic])
    report={}
    selected={}
    for family in ['insertion','all']:
        grid=[]
        for k in policies:
            if k[-1]!=family:
                continue
            vv=[values(r,k) for r in ic]
            jj=np.array([v.argmax() for v in vv])
            best=np.array([v[j] for v,j in zip(vv,jj)])
            delta=np.array([r['errors'][j]-r['base_err'] for r,j in zip(ic,jj)])
            for th in ths:
                changed=best>th
                gain=(delta*changed*weights).sum()
                grid.append((float(gain),int(changed.sum()),-th,k,th))
        gain,changes,_,k,th=min(grid)
        selected[family]=(k,th)
        report[family]=dict(policy=list(k),threshold=th,weighted_gain=-gain,changes=changes)
    print('selected',report,flush=True)
    preds={'baseline':base}
    for family,(k,th) in selected.items():
        edits=C.defaultdict(list)
        for r in dc:
            v=values(r,k)
            j=int(v.argmax())
            if j and v[j]>th:
                edits[r['id']].append((r['start'],r['end'],r['options'][j]))
        pred={}
        for i,s in base.items():
            for a,b,w in sorted(set(edits[i]),reverse=True):
                s=s[:a]+w+s[b:]
            pred[i]=norm(s)
        preds[family]=pred
    # Calibrate a learned edit-risk model with manuscript-held-out cross-fitting on inner only.
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.ensemble import HistGradientBoostingClassifier
    for r in ic:
        r['group']=inner[r['crop']]['group']
    def feat(r):
        a=r['word']
        ws=r['options']
        return np.column_stack([r['f'],[len(w)-len(a) for w in ws],[math.log1p(freq[w]) for w in ws],np.full(len(ws),len(a)),np.full(len(ws),math.log1p(freq[a])),r['insert'].astype(float),[int(any(U.combining(c) for c in w)) for w in ws]])
    for r in cases:
        r['X']=feat(r)
    def learn(rr,kind):
        xx=[]
        yy=[]
        ww=[]
        for r in rr:
            n=len(r['options'])-1
            if n<1:
                continue
            xx.extend(r['X'][1:])
            yy.extend(np.sign(r['base_err']-r['errors'][1:])+1)
            ww.extend([r['weight']/n]*n)
        X=np.asarray(xx)
        y=np.asarray(yy)
        w=np.asarray(ww)
        w/=w.mean()
        if kind=='linear':
            sc=StandardScaler().fit(X)
            mod=LogisticRegression(C=.1,max_iter=300).fit(np.clip(sc.transform(X),-8,8),y,sample_weight=w)
            return lambda x:mod.predict_proba(np.clip(sc.transform(x),-8,8))
        mod=HistGradientBoostingClassifier(max_iter=70,max_leaf_nodes=15,min_samples_leaf=40,l2_regularization=3,random_state=173).fit(X,y,sample_weight=w)
        return mod.predict_proba
    def collect(rr,fun):
        if not rr:
            return []
        p=fun(np.concatenate([r['X'] for r in rr],axis=0))
        out=[]
        i=0
        for r in rr:
            n=len(r['options'])
            out.append(p[i:i+n])
            i+=n
        return out
    g=sorted({r['group'] for r in ic})
    cross={}
    final={}
    for typ in ['linear','tree']:
        cv=[None]*len(ic)
        for h in g:
            tr=[r for r in ic if r['group']!=h]
            ii=[j for j,r in enumerate(ic) if r['group']==h]
            pp=collect([ic[j] for j in ii],learn(tr,typ))
            for j,v in zip(ii,pp):
                cv[j]=v
        cross[typ]=cv
        final[typ]=collect(dc,learn(ic,typ))
    def pick(r,p,risk,th,kind):
        v=p[:,2]-risk*p[:,0]
        v[0]=-1e9
        if kind=='insertion':
            v[~r['insert']]=-1e9
        j=int(v.argmax())
        return j if v[j]>th else 0
    for family in ['insertion','all']:
        grid=[]
        for typ,pp in cross.items():
            for risk in [.5,1.,2.,4.]:
                for th in [0,.025,.05,.1,.2,.3,.4,.5,.7,.9,1.1]:
                    jj=[pick(r,p,risk,th,family) for r,p in zip(ic,pp)]
                    gain=sum(r['weight']*(r['errors'][j]-r['base_err']) for r,j in zip(ic,jj))
                    grid.append((float(gain),sum(j!=0 for j in jj),-th,typ,risk,th))
        gain,ch,_,typ,risk,th=min(grid)
        key='learned_'+family
        report[key]=dict(model=typ,risk=risk,threshold=th,weighted_gain=-gain,changes=ch,folds=g)
        edits=C.defaultdict(list)
        for r,p in zip(dc,final[typ]):
            j=pick(r,p,risk,th,family)
            if j:
                edits[r['id']].append((r['start'],r['end'],r['options'][j]))
        pred={}
        for i,s in base.items():
            for a,b,w in sorted(set(edits[i]),reverse=True):
                s=s[:a]+w+s[b:]
            pred[i]=norm(s)
        preds[key]=pred
    write(out/'predictions.json',preds) # lock before accessing dev reference strings
    ref={r['id']:norm(r['reference']) for r in load(d/'dev100_references.jsonl') if r['id'] in base}
    n=sum(map(len,ref.values()))
    nw=sum(len(w.split()) for w in ref.values())
    met={}
    for k,p in preds.items():
        e=sum(L.distance(ref[i],s) for i,s in p.items())
        w=sum(L.distance(ref[i].split(),s.split()) for i,s in p.items())
        met[k]=dict(errors=e,CER=e/n,word_errors=w,WER=w/nw,changed_lines=sum(s!=base[i] for i,s in p.items()))
    result=dict(scope='Fit-only training, inner calibration and manuscript-cross-fitted risk training using clean, real greedy-confusion and simulated deletion word anchors; fresh neural word-crop inference, cached line baseline; repeated dev, not independent test.',cases=dict(C.Counter(r['split'] for r in cases)),candidate_count=len(allw),policies=len(policies),inner_weighted_baseline=float((base_err*weights).sum()),choices=report,metrics=met,chars=n,words=nw)
    write(out/'fusion_report.json',result)
    print(result,flush=True)


# Agreement between correction streams

def changes(a,b):
    return {(o.src_start,o.src_end,b[o.dest_start:o.dest_end]) for o in L.opcodes(a,b) if o.tag!='equal'}
def conflicts(x,y):
    a,b,_=x
    c,d,_=y
    return (a<d and c<b) or (a==b and c<=a<=d) or (c==d and a<=c<=b)
def apply(a,edits):
    for l,r,v in sorted(edits,reverse=True):
        a=a[:l]+v+a[r:]
    return norm(a)
def evaluate_agreement(root,out,local_predictions):
    a=read(root/'v159/word_visual_predictions.json')['lexical']
    b=read(local_predictions)
    c=read(out/'predictions.json')['learned_all']
    p={k:{} for k in ['agreement','safe_union','local_visual','spatial_attention']}
    assert set(a)==set(b)==set(c)
    for i,s in a.items():
        x,y=changes(s,b[i]),changes(s,c[i])
        common=x&y
        union=common|{v for v in x-y if not any(conflicts(v,w) for w in y-x)}|{v for v in y-x if not any(conflicts(v,w) for w in x-y)}
        p['agreement'][i]=apply(s,common)
        p['safe_union'][i]=apply(s,union)
        p['local_visual'][i]=b[i]
        p['spatial_attention'][i]=c[i]
    write(out/'merge_predictions.json',p)
    ref={r['id']:norm(r['reference']) for r in map(json.loads,(root/'MAKHZAN_v141/data/dev100_references.jsonl').read_text().splitlines()) if r['id'] in a}
    n=sum(map(len,ref.values()))
    nw=sum(len(w.split()) for w in ref.values())
    m={}
    for k,q in p.items():
        e=sum(L.distance(ref[i],s) for i,s in q.items())
        w=sum(L.distance(ref[i].split(),s.split()) for i,s in q.items())
        m[k]=dict(errors=e,CER=e/n,word_errors=w,WER=w/nw,changed_lines=sum(s!=a[i] for i,s in q.items()))
    rep=dict(scope='Post-hoc exploratory merge of frozen outputs; no labels in merge rules; same exposed dev; not a new held-out result.',metrics=m)
    write(out/'merge_report.json',rep)
    print(rep)

# Command-line interface

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['replay', 'train'],
                        help='Replay cached corrections or retrain both correction streams.')
    parser.add_argument('--root', type=Path, required=True,
                        help='Private ocrwork directory containing the corpus and caches.')
    parser.add_argument('--out', type=Path, default=Path('results'),
                        help='New output directory; existing directories are not overwritten.')
    args = parser.parse_args()
    root = args.root.resolve()
    out = args.out.resolve()
    required = ['v159/word_visual_predictions.json',
                'MAKHZAN_v141/data/dev100_references.jsonl']
    if args.mode == 'replay':
        required += ['v172/conservative_predictions.json', 'v173/predictions.json']
    else:
        required += ['v124/patches.json', 'v124/patches.npz', 'v125/words.json',
                     'v125/inner_negatives.json', 'v126/expanded.json',
                     'v126/expanded.npz', 'v122/predictions.json',
                     'v127/features_locked.json', 'MAKHZAN_v141/data/fit_references.jsonl',
                     'MAKHZAN_v141/data/inner_references.jsonl']
    missing = [name for name in required if not (root / name).is_file()]
    if missing:
        parser.error('Missing private inputs: ' + ', '.join(missing))
    out.mkdir(parents=True, exist_ok=False)
    if args.mode == 'replay':
        # Copy only the cached candidate stream; never modify the original inputs.
        write(out / 'predictions.json', read(root / 'v173/predictions.json'))
        evaluate_agreement(root, out, root / 'v172/conservative_predictions.json')
    else:
        local = out / 'local'
        attention = out / 'attention'
        train_local(root, local)
        correct_local(root, local)
        train_attention(root, attention, 10)
        refine_attention(root, attention / 'refined', 8)
        correct_attention(root, attention)
        evaluate_agreement(root, attention, local / 'conservative_predictions.json')
    print('Results written to', out)


if __name__ == '__main__':
    main()

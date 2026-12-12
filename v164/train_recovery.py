"""Fine-tune a CPU word recognizer with targeted deletion/over-insertion negatives."""
import argparse,collections as C,json,math,re,sys
from pathlib import Path
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
from rapidfuzz.distance import Levenshtein as L
from recover import direct,norm,strip,read,load

class Model(nn.Module):
    def __init__(self,n):
        super().__init__();self.cnn=nn.Sequential(nn.Conv2d(1,12,5,stride=2,padding=2),nn.BatchNorm2d(12),nn.ReLU(),nn.MaxPool2d((2,1)),nn.Conv2d(12,24,3,padding=1),nn.BatchNorm2d(24),nn.ReLU(),nn.MaxPool2d((2,2)),nn.Conv2d(24,32,3,padding=1),nn.BatchNorm2d(32),nn.ReLU(),nn.MaxPool2d((3,1)));self.rnn=nn.GRU(64,40,batch_first=True,bidirectional=True);self.out=nn.Linear(80,n)
    def forward(self,x):return self.out(self.rnn(self.cnn(x).permute(0,3,1,2).flatten(2))[0]).log_softmax(-1)

def run(root,out):
    torch.set_num_threads(3);torch.manual_seed(164);rng=np.random.default_rng(164); ck=torch.load(root/'v137/all_margin.pt',weights_only=True);vocab=ck['vocab'];m=Model(len(vocab)+1);m.load_state_dict(ck['state']); fit=read(root/'v126/expanded.json'); words=read(root/'v125/words.json');inner=[r for r in words if r['split']=='inner'];dev=[r for r in words if r['split']=='dev100'];assert not {r['group'] for r in fit}&{r['group'] for r in inner+dev};assert not {r['group'] for r in inner}&{r['group'] for r in dev}
    z=np.load(root/'v124/patches.npz')['word'][:,0]; tensor=lambda a:(255-torch.from_numpy(a.copy()).float())[:,None]/255;X=tensor(np.load(root/'v126/expanded.npz')['x']);I=tensor(z[[r['patch'] for r in inner]]);D=tensor(z[[r['patch'] for r in dev]])
    valid=lambda s:bool(s) and all(c in vocab for c in s) and len(s)+sum(a==b for a,b in zip(s,s[1:]))<=24
    lex=C.Counter(norm(r['word']) for r in fit);idx=C.defaultdict(set)
    for w in lex:
        for j in range(len(w)):
            if strip(w[j]):idx[w[:j]+w[j+1:]].add(w)
    def neg(r,random=False):
        w=norm(r['word']); a=norm(r.get('wrong') or ''); short=sorted({w[:j]+w[j+1:] for j in range(len(w)) if strip(w[j]) and valid(w[:j]+w[j+1:])});long=sorted(x for x in idx[w] if valid(x));out=[]
        if a in short:out.append(a)
        elif short:out.append(short[int(rng.integers(len(short)))] if random else short[len(short)//2])
        if long:out.append(long[int(rng.integers(len(long)))] if random else max(long,key=lambda x:(lex[x],x)))
        return out
    train=[i for i,r in enumerate(fit) if valid(norm(r['word'])) and neg(r)]; real=sum(bool(r.get('wrong')) and len(norm(r['word']))==len(norm(r['wrong']))+1 and L.distance(norm(r['word']),norm(r['wrong']))==1 for r in fit)
    inner_pairs=[(j,norm(r['word']),v) for j,r in enumerate(inner) if valid(norm(r['word'])) for v in neg(r)];
    @torch.inference_mode()
    def infer(x):m.eval();return torch.cat([m(b) for b in x.split(128)]).cpu()
    def pair_eval():
        p=infer(I);vals=[direct(p[j],[a,b],vocab) for j,a,b in inner_pairs]; delta=np.array([a-b for a,b in vals]); finite=np.isfinite(delta);return dict(pairs=int(finite.sum()),accuracy=float((delta[finite]>0).mean()),mean_margin=float(delta[finite].mean()))
    hist=[dict(epoch=0,**pair_eval())];print('start',hist[-1],len(train),real,flush=True);best=hist[0]['accuracy'];state={k:v.clone() for k,v in m.state_dict().items()};best_epoch=0;opt=torch.optim.AdamW(m.parameters(),lr=.0008,weight_decay=.0001)
    def losses(lp,ss):
        ys=[[vocab[c] for c in w[::-1]] for w in ss];return F.ctc_loss(lp.transpose(0,1),torch.tensor(sum(ys,[])),torch.full((len(ys),),lp.shape[1]),torch.tensor(list(map(len,ys))),reduction='none')
    for ep in range(1,4):
        m.train();ls=[]
        for ii in np.array_split(rng.permutation(train),int(np.ceil(len(train)/128))):
            x=X[ii];lp=m(x);ss=[norm(fit[i]['word']) for i in ii];pos=losses(lp,ss);js=[];ns=[]
            for j,i in enumerate(ii):
                for v in neg(fit[i],True):js.append(j);ns.append(v)
            ng=losses(lp[js],ns);loss=(pos/torch.tensor(list(map(len,ss)))).mean()+.6*F.softplus((pos[js]-ng+1)/2).mean();opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();ls.append(float(loss.detach()))
        h=dict(epoch=ep,loss=float(np.mean(ls)),**pair_eval());hist.append(h);print(h,flush=True)
        if h['accuracy']>best:best=h['accuracy'];best_epoch=ep;state={k:v.clone() for k,v in m.state_dict().items()}
    m.load_state_dict(state);post=infer(D);torch.save(dict(state=state,vocab=vocab,epoch=best_epoch),out/'recovery_model.pt');torch.save(post,out/'word_posteriors.pt');
    rows=read(out/'features.json');lookup={(r['id'],r['start']):j for j,r in enumerate(dev)};anchor={r['id']:norm(r['pred']['shape_joint_fixed']) for r in read(root/'v122/predictions.json')}
    for r in rows:
        i=r['id'];a=r['base'];aw=list(re.finditer(r'\S+',a));bw=list(re.finditer(r'\S+',anchor[i]));mp={}
        for o in L.opcodes([strip(x.group()) for x in aw],[strip(x.group()) for x in bw]):
            if o.tag=='equal':
                for j,k in zip(range(o.src_start,o.src_end),range(o.dest_start,o.dest_end)):mp[aw[j].start()]=lookup.get((i,bw[k].start()))
        f=np.asarray(r['f']).reshape(-1,11);v=[]
        for l,u,w in r['ops']:
            b=mp.get(l);q=direct(post[b],[a[l:u],w],vocab) if b is not None else [np.nan,np.nan];v.append(q[1]-q[0])
        r['f']=np.column_stack([f,v]);
    refs={r['id']:norm(r['reference']) for r in load(root/'MAKHZAN_v141/data/dev100_references.jsonl')};groups=sorted({r['group'] for r in rows});base={r['id']:r['base'] for r in rows};policies=[(a,b,c,s) for a in [0,.5,1] for b in [.25,.5,1] for c in [0,.5,1] for s in [1,2]];ts=[0,.5,1,2,3,4,6,8,1e9]
    def predict(r,k,t):
        a,b,c,s=k;f=r['f'];v=r['base']; val=a*np.nan_to_num(f[:,7:10],nan=-30,neginf=-30,posinf=-30).mean(1)+b*f[:,0]+.25*f[:,1]+c*np.nan_to_num(f[:,11],nan=0,neginf=-30,posinf=-30);taken=[]
        for j in np.argsort(-val,kind='stable'):
            if val[j]<=t:break
            if f[j,2]<s or (c>0 and not np.isfinite(f[j,11])):continue
            l,u,w=r['ops'][j]
            if any(l<q and p<u for p,q,_ in taken):continue
            taken.append((l,u,w))
        for l,u,w in sorted(taken,reverse=True):v=v[:l]+w+v[u:]
        return norm(v)
    ps={'baseline':base,'nested':{},**{str(k):{} for k in policies}};choices={}
    for g in groups:
        tr=[r for r in rows if r['group']!=g];te=[r for r in rows if r['group']==g];sel={}
        for k in policies:
            e,_,t=min((sum(L.distance(refs[r['id']],predict(r,k,t)) for r in tr),-t,t) for t in ts);sel[k]=(e,t)
            for r in te:ps[str(k)][r['id']]=predict(r,k,t)
        k=min(sel,key=lambda k:sel[k][0]);choices[g]={'family':str(k),'threshold':sel[k][1]}
        for r in te:ps['nested'][r['id']]=ps[str(k)][r['id']]
    n=sum(len(refs[i]) for i in base);nw=sum(len(refs[i].split()) for i in base);metrics={}
    for k,p in ps.items():
        dif=[L.distance(refs[i],v)-L.distance(refs[i],base[i]) for i,v in p.items()];e=sum(L.distance(refs[i],v) for i,v in p.items());w=sum(L.distance(refs[i].split(),v.split()) for i,v in p.items());metrics[k]=dict(errors=e,CER=e/n,word_errors=w,WER=w/nw,improved=sum(x<0 for x in dif),worse=sum(x>0 for x in dif))
    report=dict(train_words=len(train),real_single_deletion_pairs=real,inner_words=len(inner),history=hist,selected_epoch=best_epoch,local_candidates=sum(int(np.isfinite(r['f'][:,11]).sum()) for r in rows),families=len(policies),metrics=metrics,choices=choices,scope='Fresh word-crop inference; fit-only mixed real/synthetic negatives; inner pair selection uses generated negatives; repeated dev, no independent test.')
    (out/'train_report.json').write_text(json.dumps(report,indent=2));(out/'train_predictions.json').write_text(json.dumps(ps,ensure_ascii=False,indent=2));print(sorted((v['errors'],k,v['word_errors']) for k,v in metrics.items())[:12]);print('nested',metrics['nested'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.root,a.out)

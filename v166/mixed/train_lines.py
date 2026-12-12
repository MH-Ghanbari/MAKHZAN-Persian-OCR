import json,unicodedata,re,collections,time
from pathlib import Path
import numpy as np,torch
from PIL import Image,ImageOps
from torch import nn
from torch.nn import functional as F
from rapidfuzz.distance import Levenshtein as L
R=Path(__file__).resolve().parent; ROOT=R.parent.parent; D=ROOT/'MAKHZAN_v141/data'
torch.set_num_threads(3);torch.manual_seed(167);rng=np.random.default_rng(167)
read=lambda p:json.loads(p.read_text()); load=lambda p:[json.loads(s) for s in p.read_text().splitlines() if s.strip()];write=lambda p,x:p.write_text(json.dumps(x,ensure_ascii=False,indent=2));norm=lambda s:re.sub(r'\s+',' ',unicodedata.normalize('NFC',s).translate(str.maketrans({'ي':'ی','ك':'ک','ى':'ی'}))).strip()
old={r['id']:norm(r['pred']['single_fit_benefit_harm_True_0']) for r in read(ROOT/'v150/exact_predictions.json')}
ck=torch.load(ROOT/'v166/line_model.pt',weights_only=True);vocab=dict(ck['vocab']);fitrefs={r['id']:norm(r['reference']) for r in load(D/'fit_references.jsonl')}
for c in sorted(set(''.join(fitrefs.values()))-set(vocab)):vocab[c]=len(vocab)+1
inv={v:k for k,v in vocab.items()}
class Model(nn.Module):
 def __init__(self):
  super().__init__();self.cnn=nn.Sequential(nn.Conv2d(1,12,5,stride=2,padding=2),nn.BatchNorm2d(12),nn.ReLU(),nn.MaxPool2d((2,1)),nn.Conv2d(12,24,3,padding=1),nn.BatchNorm2d(24),nn.ReLU(),nn.MaxPool2d((2,2)),nn.Conv2d(24,32,3,padding=1),nn.BatchNorm2d(32),nn.ReLU(),nn.MaxPool2d((3,1)));self.rnn=nn.GRU(64,40,batch_first=True,bidirectional=True);self.out=nn.Linear(80,len(vocab)+1);self.branches=nn.ModuleList(nn.Conv1d(80,24,3,padding=d,dilation=d) for d in (1,2,4));self.merge=nn.Conv1d(72,80,1);nn.init.zeros_(self.merge.weight);nn.init.zeros_(self.merge.bias);self.ln=nn.LayerNorm(80)
 def forward(self,x):
  h=self.rnn(self.cnn(x).permute(0,3,1,2).flatten(2))[0];z=self.ln(h).transpose(1,2);z=self.merge(torch.cat([F.gelu(c(z)) for c in self.branches],1)).transpose(1,2);return self.out(h+z).log_softmax(-1)
def decode(lp):
 a=lp.argmax(-1).tolist();return norm(''.join(inv[k] for j,k in enumerate(a) if k and (j==0 or k!=a[j-1]))[::-1])
def data(split):
 refs={r['id']:norm(r['reference']) for r in load(D/f'{split}_references.jsonl')};rows=[]
 for r in load(D/split/'manifest.jsonl'):
  if split=='dev100' and r['id'] not in old:continue
  s=refs[r['id']];im=ImageOps.autocontrast(Image.open(D/split/r['image']).convert('L'),cutoff=1);w=max(192,min(1024,round(im.width/im.height*96)));w=(w+3)//4*4;x=1-np.asarray(im.resize((w,48),Image.Resampling.BILINEAR),dtype=np.float32)/255
  y=[vocab.get(c,-1) for c in s[::-1]];valid=all(k>0 for k in y) and len(y)+sum(a==b for a,b in zip(y,y[1:]))<=w//4;rows.append(dict(r,ref=s,x=x,y=y,w=w,valid=valid))
 return rows
fit,inner,dev=[data(s) for s in ['fit','inner','dev100']];assert not {r['group'] for r in fit}&{r['group'] for r in inner+dev};assert not {r['group'] for r in inner}&{r['group'] for r in dev}
co=collections.Counter();subs=collections.Counter();deletions=collections.Counter();insertions=collections.Counter();groups=collections.defaultdict(lambda:[0,0]);errors=[]
for r in dev:
 s=r['ref'];p=old[r['id']];g=r['group'];groups[g][0]+=L.distance(s,p);groups[g][1]+=len(s)
 for e in L.editops(s,p):
  co[e.tag]+=1
  if e.tag=='replace':subs[(s[e.src_pos],p[e.dest_pos])]+=1
  elif e.tag=='delete':deletions[s[e.src_pos]]+=1
  else:insertions[p[e.dest_pos]]+=1
 errors.append(dict(id=r['id'],group=g,reference=s,prediction=p,errors=L.distance(s,p),chars=len(s)))
audit=dict(errors=sum(co.values()),chars=sum(r['chars'] for r in errors),types=dict(co),substitutions=[[*k,v] for k,v in subs.most_common()],deletions=deletions.most_common(),insertions=insertions.most_common(),groups=dict(groups),lines=errors);write(R/'error_audit.json',audit);print('audit', {k:audit[k] for k in ['errors','chars','types','groups']},flush=True)
m=Model();st=m.state_dict()
for k,v in ck['state'].items():
 if st[k].shape==v.shape:st[k]=v
 elif k.startswith('out.'):st[k][:v.shape[0]]=v
m.load_state_dict(st)
def batch(rows):
 w=max(r['w'] for r in rows);a=np.zeros((len(rows),1,48,w),np.float32)
 for j,r in enumerate(rows):a[j,0,:,:r['w']]=r['x']
 return torch.from_numpy(a),torch.tensor([r['w']//4 for r in rows])
@torch.inference_mode()
def infer(rows):
 m.eval();ret={}
 for r in rows:
  x,n=batch([r]);ret[r['id']]=m(x)[0,:n[0]].cpu()
 return ret
def metrics(rows,ps):
 pred={r['id']:decode(ps[r['id']]) for r in rows};e=sum(L.distance(r['ref'],pred[r['id']]) for r in rows);c=sum(len(r['ref']) for r in rows);return dict(errors=e,chars=c,CER=e/c),pred
history=[];t=time.monotonic();base,_=metrics(inner,infer(inner));print('start',base,'valid',sum(r['valid'] for r in fit),flush=True);best=base['CER'];bestst={k:v.clone() for k,v in m.state_dict().items()};bestep=0
valid=[r for r in fit if r['valid']]; crops=read(ROOT/'v126/expanded.json'); pixels=np.load(ROOT/'v126/expanded.npz')['x']; assert not {r['group'] for r in crops}&{r['group'] for r in inner+dev}; pool=[j for j,r in enumerate(crops) if r['script']=='nastaliq' and all(c in vocab for c in norm(r['word'])) and norm(r['word'])];
# Compose short synthetic lines only from labeled fit word crops; RTL order.
def synthetic():
 ret=[]
 for _ in range(240):
  ids=rng.choice(pool,size=int(rng.integers(2,7)),replace=True);ws=[norm(crops[j]['word']) for j in ids];parts=[]
  for j in ids[::-1]:
   a=1-pixels[j].astype(np.float32)/255; cols=np.flatnonzero(a.max(0)>.12);a=a[:,max(0,cols[0]-2):min(a.shape[1],cols[-1]+3)] if len(cols) else a;parts.extend([a,np.zeros((48,8),np.float32)])
  x=np.concatenate(parts,axis=1);w=max(192,(x.shape[1]+3)//4*4);y=[vocab[c] for c in ' '.join(ws)[::-1]];w=max(w,4*(len(y)+sum(a==b for a,b in zip(y,y[1:]))));x=np.pad(x,((0,0),(0,w-x.shape[1])));ret.append(dict(x=x,w=w,y=y,script='synthetic'))
 return ret
opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.0001)
for ep in range(1,9):
 m.train();freeze=False
 for p in m.cnn.parameters():p.requires_grad_(not freeze)
 if freeze:m.cnn.eval()
 else:
  for g in opt.param_groups:g['lr']=.0006
 order=sorted(valid+synthetic(),key=lambda r:r['w']+rng.uniform(-28,28));batches=[order[i:i+16] for i in range(0,len(order),16)];rng.shuffle(batches);losses=[]
 for rr in batches:
  x,n=batch(rr);b=len(rr);th=torch.zeros(b,2,3);th[:,0,0]=1+torch.rand(b)*.04-.02;th[:,1,1]=1+torch.rand(b)*.12-.06;th[:,1,0]=(torch.rand(b)-.5)*.045;th[:,1,2]=(torch.rand(b)-.5)*.06
  x=F.grid_sample(x,F.affine_grid(th,x.shape,align_corners=False),align_corners=False);x=(x*(.85+.3*torch.rand(b,1,1,1))+torch.randn_like(x)*.012).clamp(0,1)
  y=torch.tensor(sum([r['y'] for r in rr],[]));lens=torch.tensor([len(r['y']) for r in rr]);lp=m(x);per=F.ctc_loss(lp.transpose(0,1),y,n,lens,zero_infinity=True,reduction='none')/lens;weights=torch.tensor([2. if r['script']=='nastaliq' else .5 if r['script']=='synthetic' else 1. for r in rr]);loss=(per*weights).sum()/weights.sum();opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),5);opt.step();losses.append(float(loss.detach()))
 met,_=metrics(inner,infer(inner));history.append(dict(epoch=ep,loss=float(np.mean(losses)),**met));print(history[-1],round(time.monotonic()-t,1),flush=True)
 if met['CER']<best:best=met['CER'];bestep=ep;bestst={k:v.clone() for k,v in m.state_dict().items()}
 torch.save(dict(state=bestst,vocab=vocab,epoch=bestep),R/'line_model.pt');write(R/'training.json',dict(baseline=base,fit=len(valid),fit_nastaliq=sum(r['script']=='nastaliq' for r in valid),parameters=sum(p.numel() for p in m.parameters()),inner=len(inner),history=history,best_epoch=bestep))
m.load_state_dict(bestst);ps=infer(dev);met,pred=metrics(dev,ps);torch.save(ps,R/'dev_posteriors.pt');write(R/'visual_predictions.json',pred);write(R/'visual_report.json',dict(standalone=met,selected_epoch=bestep,baseline_audit_errors=audit['errors'],seconds=time.monotonic()-t));print('final',met,flush=True)

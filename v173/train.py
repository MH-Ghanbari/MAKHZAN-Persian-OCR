"""CPU local word OCR: 2D attention decoder and independent length supervision."""
import argparse,json,math,time,unicodedata as U
from pathlib import Path
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
from rapidfuzz.distance import Levenshtein as L

def norm(s):return ' '.join(U.normalize('NFC',s).translate(str.maketrans('يكى','یکی')).split())
def read(p):return json.loads(p.read_text())
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
PAD,BOS,EOS,UNK=0,1,2,3
class OCR(nn.Module):
 def __init__(self,n):
  super().__init__();d=48
  self.cnn=nn.Sequential(nn.Conv2d(1,16,3,2,1),nn.BatchNorm2d(16),nn.GELU(),nn.Conv2d(16,32,3,2,1),nn.BatchNorm2d(32),nn.GELU(),nn.Conv2d(32,d,3,2,1),nn.BatchNorm2d(d),nn.GELU(),nn.Conv2d(d,d,3,1,1),nn.BatchNorm2d(d),nn.GELU())
  self.pos=nn.Parameter(torch.randn(1,72,d)*.05);self.emb=nn.Embedding(n,d,padding_idx=PAD);self.tp=nn.Parameter(torch.randn(1,18,d)*.05)
  self.dec=nn.TransformerDecoder(nn.TransformerDecoderLayer(d,4,96,.1,batch_first=True,norm_first=True),1,norm=nn.LayerNorm(d));self.out=nn.Linear(d,n);self.length=nn.Sequential(nn.Linear(d*2,48),nn.GELU(),nn.Linear(48,17))
 def encode(self,x):
  h=self.cnn(x).flatten(2).transpose(1,2);length=self.length(torch.cat([h.mean(1),h.max(1).values],1));return h+self.pos,length
 def decode(self,h,t):
  e=self.emb(t)+self.tp[:,:t.shape[1]];mask=torch.triu(torch.ones(t.shape[1],t.shape[1],dtype=torch.bool,device=t.device),1);return self.out(self.dec(e,h,tgt_mask=mask,tgt_key_padding_mask=t.eq(PAD)))
 def forward(self,x,t):
  h,l=self.encode(x);return self.decode(h,t),l

def tokens(words,vocab):return torch.tensor([([BOS]+[vocab.get(c,UNK) for c in w[:16]]+[EOS]+[PAD]*17)[:18] for w in words],dtype=torch.long)
def data(root):
 fit=read(root/'v126/expanded.json');x=np.load(root/'v126/expanded.npz')['x'];r=read(root/'v125/words.json');z=np.load(root/'v124/patches.npz')['word'][:,0];inner=[a for a in r if a['split']=='inner'];dev=[a for a in r if a['split']=='dev100'];assert not {a['group'] for a in fit}&{a['group'] for a in inner+dev} and not {a['group'] for a in inner}&{a['group'] for a in dev}
 return fit,inner,dev,*[1-torch.from_numpy(a.copy()).float()[:,None]/255 for a in [x,z[[a['patch'] for a in inner]],z[[a['patch'] for a in dev]]]]
@torch.inference_mode()
def greedy(m,x,vocab):
 m.eval();inv={v:k for k,v in vocab.items()};ret=[]
 for b in x.split(64):
  h,_=m.encode(b);t=torch.full((len(b),1),BOS);done=torch.zeros(len(b),dtype=torch.bool)
  for _ in range(17):
   p=m.decode(h,t)[:,-1];p[:,[PAD,BOS,UNK]]=-1e9;k=p.argmax(1);k=torch.where(done,torch.full_like(k,EOS),k);t=torch.cat([t,k[:,None]],1);done|=k.eq(EOS)
   if done.all():break
  for row in t[:,1:].tolist():ret.append(''.join(inv.get(k,'') for k in (row[:row.index(EOS)] if EOS in row else row)))
 return ret
@torch.inference_mode()
def scores(m,h,words,vocab):
 t=tokens(words,vocab);p=m.decode(h,t[:,:-1]).log_softmax(-1);y=t[:,1:];return (p.gather(-1,y[:,:,None]).squeeze(-1)*y.ne(PAD)).sum(1).numpy()
@torch.inference_mode()
def evaluate(m,x,words,vocab,neg):
 m.eval();loss=[];length=[];pair=[];deletion=[];shuffle=[]
 for i in range(0,len(words),64):
  j=min(i+64,len(words));h,l=m.encode(x[i:j]);w=words[i:j];t=tokens(w,vocab);p=m.decode(h,t[:,:-1]);y=t[:,1:];loss.append((float(F.cross_entropy(p.flatten(0,1),y.flatten(),ignore_index=PAD,reduction='sum')),int(y.ne(PAD).sum())));length.extend((l.argmax(1)==torch.tensor(list(map(len,w))).clamp(max=16)).tolist())
  a=scores(m,h,w,vocab);b=scores(m,h.roll(1,0),w,vocab);shuffle.extend((a>b).tolist())
  for k in range(5):
   alt=[n[k] for n in neg[i:j]];q=scores(m,h,alt,vocab);pair.extend(((a>q)+.5*(a==q)).tolist());deletion.extend(float((a[z]>q[z])+.5*(a[z]==q[z])) for z,v in enumerate(alt) if len(v)<len(w[z]))
 return dict(nll=sum(a for a,b in loss)/sum(b for a,b in loss),length_accuracy=float(np.mean(length)),pair_accuracy=float(np.mean(pair)),deletion_pair_accuracy=float(np.mean(deletion)),image_shuffle_accuracy=float(np.mean(shuffle)),pairs=len(pair),deletion_pairs=len(deletion))
def main(root,out,epochs):
 torch.set_num_threads(3);torch.manual_seed(173);rng=np.random.default_rng(173);out.mkdir(exist_ok=True,parents=True);fit,inner,dev,x,xi,xd=data(root);words=[norm(r['word']) for r in fit];iw=[norm(r['word']) for r in inner];vocab={c:i+4 for i,c in enumerate(sorted(set(''.join(words))))};m=OCR(len(vocab)+4);opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.0002);y=tokens(words,vocab);neg=read(root/'v125/inner_negatives.json');assert len(neg)==len(iw);best=math.inf;hist=[];t0=time.monotonic()
 print('fit',len(fit),'inner',len(inner),'params',sum(p.numel() for p in m.parameters()),flush=True)
 for ep in range(1,epochs+1):
  m.train();losses=[];opt.param_groups[0]['lr']=.002 if ep<=6 else .001 if ep<=10 else .0005
  for ii in np.array_split(rng.permutation(len(x)),math.ceil(len(x)/96)):
   a=x[ii];b=len(a);theta=torch.zeros(b,2,3);theta[:,0,0]=1+(torch.rand(b)-.5)*.10;theta[:,1,1]=1+(torch.rand(b)-.5)*.12;theta[:,0,2]=(torch.rand(b)-.5)*.08;theta[:,1,2]=(torch.rand(b)-.5)*.10;theta[:,1,0]=(torch.rand(b)-.5)*.10;a=F.grid_sample(a,F.affine_grid(theta,a.shape,align_corners=False),align_corners=False);a=(a*(.85+.3*torch.rand(b,1,1,1))+torch.randn_like(a)*.008).clamp(0,1)
   t=y[ii];p,l=m(a,t[:,:-1]);target=t[:,1:];loss=F.cross_entropy(p.flatten(0,1),target.flatten(),ignore_index=PAD,label_smoothing=.03)+.25*F.cross_entropy(l,target.ne(PAD).sum(1)-1);opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),2);opt.step();losses.append(float(loss.detach()))
  met=evaluate(m,xi,iw,vocab,neg);hist.append(dict(epoch=ep,train_loss=float(np.mean(losses)),**met));print(hist[-1],round(time.monotonic()-t0,1),flush=True)
  if met['nll']<best:best=met['nll'];torch.save(dict(state=m.state_dict(),vocab=vocab,epoch=ep),out/'model.pt')
  write(out/'training.json',dict(fit=len(fit),inner=len(inner),parameters=sum(p.numel() for p in m.parameters()),history=hist))
 ck=torch.load(out/'model.pt',weights_only=True);m.load_state_dict(ck['state']);pred=greedy(m,xi,vocab);err=sum(L.distance(a,b) for a,b in zip(iw,pred));n=sum(map(len,iw));rep=dict(epoch=ck['epoch'],inner_char_errors=err,inner_chars=n,inner_CER=err/n,inner_exact=sum(a==b for a,b in zip(iw,pred)),inner_words=len(iw),**evaluate(m,xi,iw,vocab,neg),seconds=time.monotonic()-t0);write(out/'visual_report.json',rep);write(out/'inner_greedy.json',pred);print('selected',rep,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--epochs',type=int,default=10);a=p.parse_args();main(a.root,a.out,a.epochs)

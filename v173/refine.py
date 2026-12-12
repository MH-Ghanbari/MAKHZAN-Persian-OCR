"""Fine-tune the 2D reader on real OCR confusions and single-character deletions."""
from train import *
def main(root,out,epochs):
 torch.set_num_threads(3);torch.manual_seed(174);rng=np.random.default_rng(174);out.mkdir(exist_ok=True,parents=True);fit,inner,dev,x,xi,xd=data(root);words=[norm(r['word']) for r in fit];iw=[norm(r['word']) for r in inner];ck=torch.load(out.parent/'model.pt',weights_only=True);vocab=ck['vocab'];m=OCR(len(vocab)+4);m.load_state_dict(ck['state']);opt=torch.optim.AdamW(m.parameters(),lr=.0008,weight_decay=.0002);y=tokens(words,vocab);neg=read(root/'v125/inner_negatives.json');best=-1.;hist=[];t0=time.monotonic();
 for ep in range(1,epochs+1):
  m.train();losses=[]
  for ii in np.array_split(rng.permutation(len(x)),math.ceil(len(x)/96)):
   a=x[ii];b=len(a);theta=torch.zeros(b,2,3);theta[:,0,0]=1+(torch.rand(b)-.5)*.10;theta[:,1,1]=1+(torch.rand(b)-.5)*.12;theta[:,0,2]=(torch.rand(b)-.5)*.08;theta[:,1,2]=(torch.rand(b)-.5)*.10;theta[:,1,0]=(torch.rand(b)-.5)*.10;a=F.grid_sample(a,F.affine_grid(theta,a.shape,align_corners=False),align_corners=False);a=(a*(.85+.3*torch.rand(b,1,1,1))+torch.randn_like(a)*.008).clamp(0,1)
   w=[words[i] for i in ii];bad=[]
   for i,s in zip(ii,w):
    z=fit[i]['wrong'];z=norm(z) if z else '';j=int(rng.integers(len(s)))
    if not z or z==s or rng.random()<.5:z=s[:j]+s[j+1:] if len(s)>1 else s+'ا'
    bad.append(z)
   h,l=m.encode(a);t=y[ii];v=tokens(bad,vocab);p=m.decode(h,t[:,:-1]);q=m.decode(h,v[:,:-1]);t=t[:,1:];v=v[:,1:];score=lambda p,t:(p.log_softmax(-1).gather(-1,t[:,:,None]).squeeze(-1)*t.ne(PAD)).sum(1)/t.ne(PAD).sum(1).clamp(min=1)
   loss=F.cross_entropy(p.flatten(0,1),t.flatten(),ignore_index=PAD,label_smoothing=.03)+.25*F.cross_entropy(l,t.ne(PAD).sum(1)-1)+.5*F.softplus((score(q,v)-score(p,t))*3).mean();opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),2);opt.step();losses.append(float(loss.detach()))
  met=evaluate(m,xi,iw,vocab,neg);hist.append(dict(epoch=ep,train_loss=float(np.mean(losses)),**met));print(hist[-1],round(time.monotonic()-t0,1),flush=True)
  obj=met['pair_accuracy']+.5*met['deletion_pair_accuracy']-.05*met['nll']
  if obj>best:best=obj;torch.save(dict(state=m.state_dict(),vocab=vocab,epoch=ep),out/'model.pt')
  write(out/'training.json',dict(fit=len(fit),inner=len(inner),parameters=sum(p.numel() for p in m.parameters()),history=hist))
 ck=torch.load(out/'model.pt',weights_only=True);m.load_state_dict(ck['state']);pred=greedy(m,xi,vocab);err=sum(L.distance(a,b) for a,b in zip(iw,pred));n=sum(map(len,iw));rep=dict(epoch=ck['epoch'],inner_char_errors=err,inner_chars=n,inner_CER=err/n,inner_exact=sum(a==b for a,b in zip(iw,pred)),inner_words=len(iw),**evaluate(m,xi,iw,vocab,neg),seconds=time.monotonic()-t0);write(out/'visual_report.json',rep);write(out/'inner_greedy.json',pred);print('selected',rep,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--epochs',type=int,default=8);a=p.parse_args();main(a.root,a.out,a.epochs)

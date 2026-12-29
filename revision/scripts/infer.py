from train import *
def gl(n):
 x,w=np.polynomial.legendre.leggauss(n)
 return torch.tensor(np.r_[(x-1)/2,(x+1)/2],device='cuda',dtype=torch.float32),torch.tensor(np.tile(w/4,2),device='cuda',dtype=torch.float32)
@torch.inference_mode()
def runit(s,r):
 folder=D/s/str(r);file=folder/'effects.npz'
 if file.exists():return
 t=time.time()
 cfg=json.loads((folder/'config.json').read_text());p=cfg['hyperparameters']
 m=LSTMModel(p['hidden_size'],p['num_layers'],p['dropout']).cuda().eval()
 m.load_state_dict(torch.load(folder/'model.pt',weights_only=True))
 data=np.load(D/(s+'.npz'));parts=['train','val','test']
 get=lambda name:torch.tensor(np.concatenate([data[name+'_'+part] for part in parts]),device='cuda')
 X=get('X');Y=get('y').flatten()
 wid=torch.tensor(.2*data['iqr'],device='cuda',dtype=torch.float32)
 pred=lambda z:torch.cat([m(q).flatten() for q in z.split(2048)])
 base=pred(X)
 n=len(data['ix_test']);nx=len(data['ix_train'])
 assert np.allclose(base[-n:].cpu().numpy(),np.load(folder/'test_pred.npy').ravel(),atol=0.0001)
 def shift(V,B,j):
  a,w=gl(j)
  steps=torch.eye(8,device='cuda')[:,None,:]*wid*a[None,:,None]
  means=[]
  for k in range(0,len(V),128):
   q=V[k:k+128]
   val=pred((q[:,None,None,:,:]+steps[None,:,:,None,:]).reshape(-1,72,8)).reshape(len(q),8,-1)
   means.append((val-B[k:k+128,None,None]).abs()@w)
  return torch.cat(means)
 eff=shift(X,base,4)
 ix=(Y<2)|(torch.arange(len(Y),device='cuda')%20==0)
 fine=shift(X[ix],base[ix],8)
 # Grouped permutation Shapley values. Each test case draws 16 training windows, reverses each order.
 rng=np.random.default_rng(1225+int(s[1:]))
 a=X[-n:];phi=torch.zeros(n,8,device='cuda');ref=torch.zeros(n,device='cuda')
 for _ in range(16):
  ids=torch.tensor(rng.integers(nx,size=n),device='cuda')
  z=X[ids];ref+=base[ids]/16
  perm=torch.tensor(rng.random((n,8)).argsort(1),device='cuda')
  for seq in [perm,perm.flip(1)]:
   temp=z.clone();b=base[ids]
   rows=torch.arange(n,device='cuda')
   for j in range(8):
    f=seq[:,j];temp[rows,:,f]=a[rows,:,f]
    q=pred(temp) if j<7 else base[-n:]
    phi[rows,f]+=(q-b)/32;b=q
 assert (phi.sum(1)+ref-base[-n:]).abs().max()<.0001
 np.savez(folder/'tmp.npz',effect=eff.cpu().numpy(),fine=fine.cpu().numpy(),ix=ix.cpu().numpy(),shap=phi.cpu().numpy(),base=base.cpu().numpy(),reference=ref.cpu().numpy())
 (folder/'tmp.npz').replace(file)
 print(s,r,'sec',round(time.time()-t,1),'difference',float((fine-eff[ix]).abs().mean()),flush=True)
for s in sites:
 for r in seeds:
  for _ in range(900):
   if (D/s/str(r)/'result.json').is_file():break
   time.sleep(2)
  runit(s,r)


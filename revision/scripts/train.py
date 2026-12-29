from pathlib import Path
import sys,json,random,hashlib,time,copy
import torch,numpy as np
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from model import LSTMModel,metrics,sha
W=Path(__file__).resolve().parents[1]
D=W/'work'

seeds=[11,23,37,53,71]
sites=['N'+str(i) for i in range(3,10)]
torch.set_num_threads(1)
def run(s,r):
 out=D/s/str(r);out.mkdir(exist_ok=True,parents=True)
 if (out/'result.json').exists():return
 t=time.time()
 p=json.loads((W/'parameters.json').read_text('utf8'))[s]
 print(s,r,p,flush=True)
 torch.manual_seed(r);np.random.seed(r);random.seed(r)
 m=LSTMModel(p['hidden_size'],p['num_layers'],p['dropout']).cuda()
 mat=np.load(D/(s+'.npz'));get=lambda k:torch.from_numpy(mat[k]).cuda()
 X,Y=get('X_train'),get('y_train');V,T=get('X_val'),get('y_val')
 opt=torch.optim.Adam(m.parameters(),lr=p['learning_rate'],capturable=True,fused=True)
 B=32
 config=dict(site=s,seed=r,hyperparameters=p,python=sys.executable,torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),batch=B,max_epochs=500,patience=30,grad_clip=1,optimizer='Adam',selection='minimum validation MSE',script=sha(Path(__file__)),source=sha(Path(__file__).resolve().parent/'model.py'),data=sha(D/(s+'.npz')))
 (out/'config.json').write_text(json.dumps(config,indent=2),encoding='utf8')
 ix=torch.arange(B,device='cuda');acc=torch.zeros((),device='cuda')
 def step():
  opt.zero_grad(set_to_none=True)
  sq=(m(X[ix])-Y[ix])**2
  loss=sq.mean();acc.add_(sq.detach().sum())
  loss.backward()
  nn.utils.clip_grad_norm_(m.parameters(),1.,foreach=True)
  opt.step()
 best=np.inf;graph=None
 with (out/'epochs.jsonl').open('w') as log:
  for ep in range(1,501):
   m.train();acc.zero_()
   for j,ind in enumerate(torch.randperm(len(X),device='cuda').split(B)):
    if len(ind)<B:
     tmp=ix;ix=ind;step();ix=tmp
    else:
     ix.copy_(ind)
     if graph is None and j>=5:
      graph=torch.cuda.CUDAGraph()
      with torch.cuda.graph(graph):step()
     if graph is not None:graph.replay()
     else:step()
   m.eval()
   with torch.no_grad():vl=((torch.cat([m(z) for z in V.split(1024)])-T)**2).mean().item()
   assert np.isfinite(vl)
   if vl<best:best=vl;be=ep;state=copy.deepcopy(m.state_dict())
   print(json.dumps(dict(epoch=ep,train=acc.item()/len(X),val=vl,sec=time.time()-t)),file=log,flush=True)
   if ep-be>=30:break
 m.load_state_dict(state)
 torch.save(state,out/'model.pt')
 with torch.no_grad():pred=torch.cat([m(z) for z in get('X_test').split(1024)]).cpu().numpy()
 np.save(out/'test_pred.npy',pred)
 result=dict(site=s,seed=r,best_epoch=be,epochs=ep,val_mse=best,**metrics(pred,mat['y_test']),sec=time.time()-t,sha=sha(out/'model.pt'))
 (out/'result.json').write_text(json.dumps(result,indent=2))
 print(result,flush=True)
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream):
  for s in sites:
   for r in seeds:run(s,r)


import torch,numpy as np,hashlib,random
from torch import nn
class LSTMModel(nn.Module):
    def __init__(self, h, n, dropout):
        super().__init__()
        self.lstm=nn.LSTM(8,h,num_layers=n,batch_first=True,dropout=dropout if n>1 else 0.0)
        self.fc=nn.Linear(h,1)
    def forward(self,x):
        return self.fc(self.lstm(x)[0][:,-1,:])
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
def metrics(pred,y):
    pred=pred.reshape(-1).astype(float); y=y.reshape(-1).astype(float)
    rmse=float(np.sqrt(np.mean((pred-y)**2))); mae=float(np.mean(np.abs(pred-y)))
    sst=np.sum((y-y.mean())**2); r2=float(1-np.sum((pred-y)**2)/sst) if sst else None
    corr=float(np.corrcoef(pred,y)[0,1]); alpha=float(np.std(pred)/np.std(y)); beta=float(np.mean(pred)/np.mean(y))
    return {'rmse':rmse,'mae':mae,'r2':r2,'kge':float(1-np.sqrt((corr-1)**2+(alpha-1)**2+(beta-1)**2))}

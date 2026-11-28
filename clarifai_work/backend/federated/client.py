import argparse
import flwr as fl
import numpy as np
import torch
from torch.utils.data import TensorDataset,DataLoader
from model import AmbiguityClassifier,get_parameters,set_parameters

def load_data(path):
    arr=np.loadtxt(path,delimiter=",",skiprows=1,dtype=np.float32)
    if arr.ndim!=2 or arr.shape[1]!=9: raise ValueError("CSV needs 8 numeric features and a label")
    return torch.tensor(arr[:,:8]),torch.tensor(arr[:,8].astype(np.int64))

class LocalClient(fl.client.NumPyClient):
    def __init__(self,path):
        self.x,self.y=load_data(path); self.model=AmbiguityClassifier()
    def get_parameters(self,config): return get_parameters(self.model)
    def fit(self,parameters,config):
        set_parameters(self.model,parameters)
        loader=DataLoader(TensorDataset(self.x,self.y),batch_size=16,shuffle=True)
        opt=torch.optim.Adam(self.model.parameters(),lr=.001)
        loss_fn=torch.nn.CrossEntropyLoss()
        self.model.train()
        for _ in range(int(config.get("local_epochs",1))):
            for x,y in loader:
                opt.zero_grad(); loss=loss_fn(self.model(x),y); loss.backward(); opt.step()
        return get_parameters(self.model),len(self.x),{"local_loss":float(loss.detach())}
    def evaluate(self,parameters,config):
        set_parameters(self.model,parameters); self.model.eval()
        with torch.no_grad():
            acc=(self.model(self.x).argmax(1)==self.y).float().mean().item()
        return 1.0-acc,len(self.x),{"accuracy":acc}

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--server",default="127.0.0.1:8080")
    parser.add_argument("--data",required=True)
    args=parser.parse_args()
    fl.client.start_client(server_address=args.server,client=LocalClient(args.data).to_client())

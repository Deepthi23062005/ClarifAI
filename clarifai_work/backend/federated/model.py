import torch
from torch import nn
class AmbiguityClassifier(nn.Module):
    def __init__(self,input_dim=8,classes=2):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(input_dim,16),nn.ReLU(),nn.Linear(16,classes))
    def forward(self,x): return self.net(x)
def get_parameters(model):
    return [v.detach().cpu().numpy() for _,v in model.state_dict().items()]
def set_parameters(model,parameters):
    keys=list(model.state_dict().keys())
    model.load_state_dict({k:torch.tensor(v) for k,v in zip(keys,parameters)},strict=True)

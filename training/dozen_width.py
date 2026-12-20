"""Construct the encoder, fixed concept selectors, scalar head and predictor."""
import torch
from torch import nn
from torch.nn import functional as F

from dozen import GAIN, checksum
from scale import SEED, Scaled


def slots(width):
    return [width*v+i for d in (4,12) for i in range(width-d,width if d==4 else width-4) for v in (0,1)]


class Named(nn.Module):
    def __init__(self,source,width):
        super().__init__()
        self.weight=nn.Parameter(source.weight[:1].detach().clone())
        self.bias=nn.Parameter(source.bias[:1].detach().clone())
        selectors=torch.zeros(8,width*2)
        selectors[torch.arange(8),slots(width)[:8]]=1.
        self.register_buffer("selectors",selectors)
        self.register_buffer("offsets",torch.zeros(8))

    def rows(self):
        return torch.cat((self.weight,self.selectors)),torch.cat((self.bias,self.offsets))

    def forward(self,z):
        return F.linear(z,*self.rows())


class Aux(nn.Module):
    def forward(self,z):
        return GAIN*z.view(len(z),2,-1)[:,:,-12:-4].transpose(1,2).reshape(-1,16)


def make(width):
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    m=Scaled(width,False)
    m.head=Named(m.head,width)
    m.extra=Aux()
    with torch.no_grad():
        m.encoder.bias[-12:].fill_(.5)
    z=torch.linspace(0,1,2*width).reshape(1,-1).requires_grad_()
    assert torch.equal(m.head(z)[:,1:],z[:,slots(width)[:8]])
    torch.testing.assert_close(m.extra(z),z[:,slots(width)[8:]]*GAIN)
    m.head(z)[0,0].backward()
    assert torch.equal(z.grad,m.head.weight.detach()) and z.grad.count_nonzero()==width*2
    m.zero_grad()
    initial=checksum([*m.encoder.parameters(),*m.head.rows(),*m.predictor.parameters()])
    return m,initial

"""The twelve target definitions and concept metrics for JEPAfish."""
import hashlib

import torch

from extra_labels import targets
from nq_targets import candidates

KEYS = ("material", "space", "activity", "king_safety")
EXTRA = ("doubled", "isolated", "passed", "exposed", "bishop_pair", "rook_access")
NAMES = KEYS + ("knight_center", "queen_mobility") + EXTRA
SCALES = (40,100,100,100,6,27,1/.12,8,8,1/.12,1,2)
# The trainer multiplies both groups' mean squared errors by 12.
# Scaling both targets and estimates here gives the extra group a weight of 16.
GAIN = (16/12)**.5


def checksum(parameters):
    return hashlib.sha256(b"".join(p.detach().cpu().numpy().tobytes() for p in parameters)).hexdigest()


@torch.no_grad()
def labels(x):
    result = torch.empty((len(x),12), device=x.device)
    result[:,:8] = targets(x)
    for b,y in zip(x.split(8192), result.split(8192)):
        y[:,8:10] = ((b>=128)&(b<192)).sum(2)>=2
        files = (b%8).long()
        pawns = torch.zeros(len(b),2,8,device=x.device)
        pawns.scatter_add_(2, files, (b<64).float())
        openness = (pawns==0).float()*(1-.5*(pawns.flip(1)>0).float())
        rooks = (b>=192)&(b<256)
        y[:,10:12] = ((openness.gather(2,files)*rooks).sum(2)/2).clamp_max(1)
    assert torch.isfinite(result).all() and result.min()>=0 and result.max()<=1
    return result


@torch.no_grad()
def auxiliary(x):
    a=labels(x)
    result=torch.empty((len(x),16),device=x.device)
    result[:,4:]=a
    for b,y in zip(x.split(4096),result.split(4096)):
        terms=candidates(b)
        y[:,:2]=terms["knight_center"]
        y[:,2:4]=terms["queen_mobility"]
    # Retain exact counts separately, including any above the trainable cap.
    counts=torch.cat((a[:,:2]*8,a[:,6:8]*16),1)
    result[:,4:6]=(.25+.12*counts[:,:2]).clamp_max(1)
    result[:,10:12]=(.25+.12*counts[:,2:]).clamp_max(1)
    assert torch.isfinite(result).all() and result.min()>=0 and result.max()<=1
    return result,counts


def decode(z,counts=None):
    out=z.clone()
    for j,scale in enumerate(SCALES):
        ix=slice(j*2,j*2+2)
        if j in (6,9):
            dest=0 if j==6 else 2
            out[:,ix]=((z[:,ix]-.25)*scale).clamp_min(0) if counts is None else counts[:,dest:dest+2]
        else:
            out[:,ix]*=scale
    return out


@torch.no_grad()
def assess(m,valid,baseline,indices):
    x,y,ids=valid
    a,counts=auxiliary(x[ids])
    truth=decode(torch.cat((y[ids,1:],a),1).double(),counts)
    z=torch.cat([m.encoder(x[b])[:,indices] for b in ids.split(4096)]).double()
    pred=decode(z)
    terms={}
    for j,name in enumerate(NAMES):
        idx=slice(2*j,2*j+2)
        actual=truth[:,idx]
        estimated=pred[:,idx]
        err=estimated-actual
        ref=baseline[idx]-actual
        r2=float(1-err.square().sum()/ref.square().sum())
        row=dict(indices=indices[idx],scale=SCALES[j],offset=.25 if j in (6,9) else 0.,
                 mae=float(err.abs().mean()),r2=r2,r2_vs_training_mean=r2,
                 baseline_mae=float(ref.abs().mean()),training_mean=baseline[idx].tolist(),
                 zero_pct=float((estimated==0).double().mean()*100),
                 rule_zero_pct=float((actual==0).double().mean()*100),
                 activation_zero_pct=float((z[:,idx]==0).double().mean()*100),
                 cp_per_activation=(100*m.head.weight[0,indices[idx]].double()).tolist())
        if j in (6,9):
            positive=actual>0
            detected=estimated>=.5
            row.update(positive_n=int(positive.sum()),above_target_cap=int((actual>6.25).sum()),
                       positive_mae=float(err[positive].abs().mean()),
                       recall_at_half=float(detected[positive].double().mean()),
                       precision_at_half=float(positive[detected].double().mean()) if detected.any() else None,
                       false_positive_rate=float(detected[~positive].double().mean()))
        terms[name]=row
    return terms

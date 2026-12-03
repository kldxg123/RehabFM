import numpy as np
from scipy.signal import resample

def describe(a):
    valid=np.any(a!=0,axis=(1,2));a=a[valid]
    if len(a)==0:return np.zeros(1,np.float32)
    # Keep channel identities and real within-window waveforms until summaries.
    x=a.transpose(1,0,2).reshape(a.shape[1],-1).astype(np.float64)
    fs=100;dx=np.diff(x,axis=-1)
    sd=x.std(-1)+1e-8;center=x-x.mean(-1,keepdims=True)
    out=[x.mean(-1),sd,np.abs(x).mean(-1),np.sqrt((x*x).mean(-1)),
         x.min(-1),x.max(-1),np.median(x,axis=-1),np.quantile(x,.25,axis=-1),np.quantile(x,.75,axis=-1),
         np.abs(dx).mean(-1),dx.std(-1),((x[:,:-1]*x[:,1:])<0).mean(-1),
         ((dx[:,:-1]*dx[:,1:])<0).mean(-1),np.mean((center/sd[:,None])**3,-1),np.mean((center/sd[:,None])**4,-1)]
    # Window dynamics, physical-frequency energy and entropy.
    aw=a.mean(-1);sw=a.std(-1)
    out += [aw.mean(0),aw.std(0),sw.mean(0),sw.std(0),aw.max(0)-aw.min(0)]
    spec=np.abs(np.fft.rfft(a,axis=-1))**2
    f=np.fft.rfftfreq(a.shape[-1],1/fs)
    total=spec.sum(-1)+1e-12
    edges=(
           [0,.5,1,2,3,5,8,12,20,40,80,fs/2+1])
    edges=sorted(set(e for e in edges if e<=fs/2+1))
    for l,h in zip(edges[:-1],edges[1:]):
        band=spec[:,:,(f>=l)&(f<h)].sum(-1)/total
        out += [band.mean(0),band.std(0)]
    prob=spec/total[:,:,None]
    out += [(-(prob*np.log(prob+1e-12)).sum(-1)).mean(0),
            f[spec.argmax(-1)].mean(0),(spec*f).sum(-1).mean(0)/(total.mean(0)+1e-12)]
    # Ordered cross-channel correlations carry anatomy/axis information lost by attention pooling.
    c=min(48,len(x));cov=np.corrcoef(x[:c]);cov=np.atleast_2d(cov)
    cov=np.nan_to_num(cov)[np.triu_indices(c,1)]
    # Smooth trajectories preserve 64 coarse phases separately for each channel.
    coarse=resample(x,64,axis=-1)
    dcoarse=np.diff(coarse,axis=-1)
    flat=np.concatenate([np.stack(out,axis=-1).reshape(-1),cov,coarse.reshape(-1),dcoarse.reshape(-1)])
    return np.nan_to_num(flat,nan=0,posinf=0,neginf=0).astype(np.float32)



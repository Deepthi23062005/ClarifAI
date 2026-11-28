import hashlib
import numpy as np
from federated.privacy import mask_client_update, aggregate_masked_updates, clip_update

def test_pairwise_masks_cancel_and_recover_mean():
    clients=['a','b','c']; shared={}
    for i,a in enumerate(clients):
        for b in clients[i+1:]: shared[(a,b)]=hashlib.sha256(f'{a}:{b}'.encode()).digest()
    updates=[np.array([.1,.2]),np.array([.2,.1]),np.array([-.1,.3])]
    masked=[]
    for cid,u in zip(clients,updates):
        m,_=mask_client_update(cid,u,clients,shared,'test',clip_norm=10)
        masked.append(m)
    avg,meta=aggregate_masked_updates(masked,noise_multiplier=0,clip_norm=10)
    assert np.allclose(avg,np.mean(updates,axis=0),atol=1e-9)
    assert meta['epsilon_single_release_bound'] is None

def test_l2_clipping_bounds_update():
    clipped,norm=clip_update(np.array([3.,4.]),1.0)
    assert norm==5.0
    assert np.isclose(np.linalg.norm(clipped),1.0)

"""Educational central-DP + pairwise-mask secure aggregation primitives.

Pairwise masks cancel in the sum, so the aggregator receives only the sum of masked
updates. This prototype assumes an authenticated out-of-band key exchange and all
clients complete the round. It is NOT a drop-in replacement for audited SecAgg+.
"""
import hashlib, hmac, math, secrets
import numpy as np

def _pairwise_mask(secret: bytes, shape, round_id: str, scale=1.0):
    n=int(np.prod(shape)); out=[]; counter=0
    while len(out)<n:
        block=hmac.new(secret,f'{round_id}:{counter}'.encode(),hashlib.sha256).digest(); counter+=1
        vals=np.frombuffer(block,dtype=np.uint32).astype(np.float64)/np.iinfo(np.uint32).max
        out.extend((vals[:]).tolist())
    return ((np.asarray(out[:n]).reshape(shape)*2.0-1.0)*scale).astype(np.float64)

def clip_update(update, clip_norm):
    arr=np.asarray(update,dtype=np.float64); norm=float(np.linalg.norm(arr))
    factor=min(1.0,clip_norm/(norm+1e-12))
    return arr*factor, norm

def mask_client_update(client_id, update, peers, pairwise_secrets, round_id, clip_norm=1.0):
    clipped, raw_norm=clip_update(update,clip_norm); masked=clipped.copy()
    for peer in peers:
        if peer==client_id: continue
        key=tuple(sorted((client_id,peer)))
        secret=pairwise_secrets[key]
        mask=_pairwise_mask(secret,masked.shape,round_id)
        masked += mask if client_id < peer else -mask
    return masked, {'client_id':client_id,'preclip_norm':raw_norm,'clipped_norm':float(np.linalg.norm(clipped))}

def aggregate_masked_updates(masked_updates, noise_multiplier=0.0, clip_norm=1.0, delta=1e-5, seed=None):
    if len(masked_updates)<2: raise ValueError('At least two clients are required')
    total=np.sum([np.asarray(x,dtype=np.float64) for x in masked_updates],axis=0)
    # Central Gaussian mechanism: sensitivity of the SUM is bounded by 2*C;
    # this deliberately conservative noise scale is for a demonstration only.
    if noise_multiplier>0:
        rng=np.random.default_rng(seed)
        total += rng.normal(0,noise_multiplier*2*clip_norm,size=total.shape)
    average=total/len(masked_updates)
    epsilon=(math.sqrt(2*math.log(1.25/delta))/noise_multiplier) if noise_multiplier>0 else None
    return average, {'clients':len(masked_updates),'noise_multiplier':noise_multiplier,'clip_norm':clip_norm,
        'delta':delta,'epsilon_single_release_bound':epsilon,
        'privacy_note':'Illustrative Gaussian mechanism bound only; compose releases with a real accountant before claiming an end-to-end epsilon.'}

def demo_round():
    ids=['client-a','client-b','client-c']; pairwise_secrets={}
    for i,a in enumerate(ids):
        for b in ids[i+1:]: pairwise_secrets[(a,b)]=secrets.token_bytes(32)
    updates=[np.array([.2,-.1,.4]),np.array([.1,.3,-.2]),np.array([-.1,.2,.1])]
    masked=[]; stats=[]; round_id=secrets.token_hex(8)
    for cid,update in zip(ids,updates):
        m,s=mask_client_update(cid,update,ids,pairwise_secrets,round_id,clip_norm=1.0); masked.append(m); stats.append(s)
    avg,privacy=aggregate_masked_updates(masked,noise_multiplier=.8,clip_norm=1.0,seed=None)
    return {'global_update':avg.tolist(),'client_stats':stats,'privacy':privacy,
            'secure_aggregation':'pairwise masks cancel; server only receives masked vectors',
            'limitations':['demo key exchange is pre-shared, not network-authenticated','no dropout recovery','not audited SecAgg+','privacy accounting is illustrative']}

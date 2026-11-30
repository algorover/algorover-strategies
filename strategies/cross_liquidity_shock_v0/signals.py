"""Cross-sectional equations on synchronized, completed hourly bars."""
from collections import deque
import numpy as np
FAMILIES=['cross_beta_residual','cross_liquidity_shock','cross_vwap_distance','cross_semivariance','cross_volume_drift','cross_drawdown_age','cross_path_efficiency','cross_volatility_spread','cross_body_pressure','cross_tail_exhaustion']
def score(family,rows):
 c=np.array([[v['close'] for v in row] for row in rows]);o=np.array([[v['open'] for v in row] for row in rows]);h=np.array([[v['high'] for v in row] for row in rows]);l=np.array([[v['low'] for v in row] for row in rows]);v=np.array([[v['volume'] for v in row] for row in rows]);r=np.diff(np.log(c),axis=0);eps=1e-15
 if family=='cross_beta_residual':
  market=r.mean(axis=1);center=market-market.mean();beta=((r-r.mean(axis=0))*center[:,None]).sum(axis=0)/(np.dot(center,center)+eps)
  return r.sum(axis=0)-beta*market.sum()
 if family=='cross_liquidity_shock':
  impact=np.abs(r)/(c[1:]*v[1:]+1);relative=impact[-1]/(np.median(impact[:-1],axis=0)+eps)
  return -r[-1]*relative
 if family=='cross_vwap_distance':return c[-1]/((c[1:]*v[1:]).sum(axis=0)/(v[1:].sum(axis=0)+eps))-1
 if family=='cross_semivariance':return ((r.clip(min=0)**2).sum(axis=0)-(r.clip(max=0)**2).sum(axis=0))/((r*r).sum(axis=0)+eps)
 if family=='cross_volume_drift':return r.sum(axis=0)*(v[-3:].mean(axis=0)/(v[1:].mean(axis=0)+eps)-1)
 if family=='cross_drawdown_age':
  # Cross-sectional time since the most recent rolling-window high versus low.
  high=np.array([np.flatnonzero(c[:,i]==c[:,i].max())[-1] for i in range(c.shape[1])]);low=np.array([np.flatnonzero(c[:,i]==c[:,i].min())[-1] for i in range(c.shape[1])]);return (high-low)/(len(rows)-1)
 if family=='cross_path_efficiency':return r.sum(axis=0)/(np.abs(r).sum(axis=0)+eps)
 if family=='cross_volatility_spread':return np.sqrt((r*r).mean(axis=0))
 if family=='cross_body_pressure':return ((c[1:]-o[1:])/(h[1:]-l[1:]+eps)*v[1:]).sum(axis=0)/(v[1:].sum(axis=0)+eps)
 if family=='cross_tail_exhaustion':return np.max(np.abs(r),axis=0)/(np.abs(r).sum(axis=0)+eps)*np.sign(r.sum(axis=0))
 raise ValueError(family)
class CrossSignals:
 def __init__(self,family,params,size):
  self.family=family;self.params=params;self.rows=deque(maxlen=params['window']+1);self.atr=np.full(size,np.nan);self.dispersions=deque(maxlen=96)
 def update(self,rows):
  close=np.array([r['close'] for r in rows]);previous=np.array([r['close'] for r in self.rows[-1]]) if self.rows else np.array([r['open'] for r in rows]);tr=np.array([max(r['high']-r['low'],abs(r['high']-p),abs(r['low']-p)) for r,p in zip(rows,previous)])
  self.atr=np.where(np.isfinite(self.atr),(13*self.atr+tr)/14,tr);self.rows.append(rows);flags=[(False,False,False,False) for r in rows]
  if len(self.rows)==self.rows.maxlen:
   values=score(self.family,list(self.rows));spread=float(np.std(values));threshold=float(np.median(self.dispersions))*self.params['cutoff'] if len(self.dispersions)==96 else float('nan');self.dispersions.append(spread)
   hour=rows[0]['open_time_ms']//3600000
   if hour%self.params['interval']==self.params['phase'] and np.isfinite(values).all() and spread>threshold:
    order=np.argsort(values*self.params['polarity'],kind='stable');k=self.params['legs']
    for i in order[:k]:flags[int(i)]=(False,True,False,False)
    for i in order[-k:]:flags[int(i)]=(True,False,False,False)
  return list(zip(flags,self.atr.tolist()))

class FrozenStream:
 def __init__(self,config):self.value=((False,False,False,False),float('nan'))
 def update(self,row):return self.value

StreamingSignals=FrozenStream

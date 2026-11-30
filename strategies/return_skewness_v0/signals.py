"""Eight causal signal equations, each evaluated on a bounded completed-bar window."""
import math
from collections import Counter,deque
import numpy as np

FAMILIES=['semivariance_balance','return_skewness','dominant_cycle','permutation_regime','linear_trend_residual','markov_return_state','volume_lead_response','directional_change']
def score(family,rows,n):
 closes=np.array([r['close'] for r in rows],dtype=float)
 returns=np.diff(np.log(closes))[-n:]
 if family=='semivariance_balance':
  return float(np.sum(returns[returns>0]**2)-np.sum(returns[returns<0]**2))
 if family=='return_skewness':
  centered=returns-returns.mean()
  return float(np.mean(centered**3)/(returns.std()**3+1e-15))
 if family in ('dominant_cycle','linear_trend_residual'):
  y=np.log(closes[-n:]);x=np.arange(n,dtype=float)-(n-1)/2
  trend=y.mean()+np.dot(x,y-y.mean())/np.dot(x,x)*x
  residual=y-trend
  if family=='linear_trend_residual':return float(residual[-1])
  coefficients=np.fft.rfft(residual)
  k=int(np.argmax(np.abs(coefficients[1:-1])))+1
  delta=1-np.exp(2j*np.pi*k*(n-1)/n)
  return float(2*np.real(coefficients[k]*delta)/n)
 if family=='permutation_regime':
  patterns=Counter(tuple(np.argsort(returns[i:i+3],kind='stable')) for i in range(n-2))
  probabilities=np.array(list(patterns.values()),dtype=float)/(n-2)
  entropy=-np.dot(probabilities,np.log(probabilities))/math.log(6)
  return float(returns[-3:].sum()*(.7-entropy))
 if family=='markov_return_state':
  signs=returns>0;current=(signs[-2],signs[-1])
  targets=[returns[i+1] for i in range(1,n-1) if (signs[i-1],signs[i])==current]
  return float(np.mean(targets)) if len(targets)>=2 else 0.
 if family=='volume_lead_response':
  volume=np.log(np.array([r['volume'] for r in rows],dtype=float)+1.)
  changes=np.diff(volume);x=changes[-n-1:-1];y=returns
  centered=x-x.mean();den=np.dot(centered,centered)
  beta=np.dot(centered,y-y.mean())/den if den>0 else 0.
  return float(y.mean()+beta*(changes[-1]-x.mean()))
 if family=='directional_change':
  prices=closes[-n:];band=np.mean([r['high']-r['low'] for r in rows[-n:]])*.8
  high=low=pivot=prices[0];state=0
  for price in prices[1:]:
   high=max(high,price);low=min(low,price)
   if state<=0 and price-low>band:state=1;pivot=low;high=price
   elif state>=0 and high-price>band:state=-1;pivot=high;low=price
  return float(state*abs(prices[-1]-pivot)/(band+1e-12))
 raise ValueError(family)

class StreamingSignals:
 def __init__(self,config):
  self.family=config['family'];self.params=config['params']
  self.rows=deque(maxlen=self.params['window']+3)
  self.magnitudes=deque(maxlen=96);self.atr=None
 def update(self,row):
  previous=self.rows[-1]['close'] if self.rows else row['open']
  tr=max(row['high']-row['low'],abs(row['high']-previous),abs(row['low']-previous))
  self.atr=tr if self.atr is None else (13*self.atr+tr)/14
  self.rows.append(row)
  value=score(self.family,list(self.rows),self.params['window']) if len(self.rows)==self.rows.maxlen else float('nan')
  finite=[v for v in self.magnitudes if math.isfinite(v)]
  threshold=float(np.median(finite))*self.params['cutoff'] if len(finite)==96 else float('nan')
  self.magnitudes.append(abs(value))
  eligible=row['open_time_ms']//3600000%6==self.params['phase']
  signed=value*self.params['polarity'] if eligible and math.isfinite(value) and math.isfinite(threshold) and abs(value)>threshold else 0.
  return (signed>0,signed<0,False,False),self.atr

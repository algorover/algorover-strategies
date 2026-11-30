"""Bounded completed-bar hypotheses. One named equation per admitted logic."""
from collections import deque
import math
import numpy as np
FAMILIES=['variance_ratio_switch','rescaled_range_regime','runs_dependency','cumulative_shock','bipower_jump_reversal','ulcer_recovery_state','volume_clustering_state','illiquidity_regime','volume_clock_momentum','volume_concentration_state','range_variance_disagreement','range_synchronization','candle_overlap_state','compression_state','failed_extension','lagged_sequence_pressure','path_efficiency_state','forecast_innovation_fade','nearest_neighbor_forecast','hour_conditioned_return','close_location_reclaim','two_bar_midpoint','three_drive_exhaustion','range_break_retest','price_volume_divergence','dry_pullback_release','effort_no_progress','prior_peak_recovery','body_dispersion_state','turning_point_balance']
def score(family,rows,n):
 c=np.array([x['close'] for x in rows],dtype=float)
 h=np.array([x['high'] for x in rows],dtype=float);l=np.array([x['low'] for x in rows],dtype=float)
 o=np.array([x['open'] for x in rows],dtype=float);v=np.array([x['volume'] for x in rows],dtype=float)
 r=np.diff(np.log(c));a=r[-n:];recent=a[-3:].sum();eps=1e-15
 if family=='variance_ratio_switch':
  multi=np.array([a[i:i+4].sum() for i in range(n-3)])
  return float((np.var(multi)/(4*np.var(a)+eps)-1)*recent)
 if family=='rescaled_range_regime':
  deviations=np.cumsum(a-a.mean());scale=(deviations.max()-deviations.min())/(a.std()+eps)
  hurst=math.log(max(scale,eps))/math.log(n)
  return float((hurst-.55)*recent)
 if family=='runs_dependency':
  signs=a>0;up=signs.sum();down=n-up;expected=1+2*up*down/n
  observed=1+np.count_nonzero(signs[1:]!=signs[:-1])
  return float((expected-observed)*a[-1])
 if family=='cumulative_shock':
  positive=negative=0.
  for z in (a-a.mean())/(a.std()+eps):
   positive=max(0.,positive+z-.25);negative=min(0.,negative+z+.25)
  return float(positive+negative)
 if family=='bipower_jump_reversal':
  continuous=math.pi/2*np.mean(np.abs(a[1:])*np.abs(a[:-1]))
  return float(-np.sign(a[-1])*max(a[-1]**2-continuous,0.))
 if family=='ulcer_recovery_state':
  prices=c[-n:];drawdowns=1-prices/np.maximum.accumulate(prices)
  return float((np.mean(drawdowns)-drawdowns[-1])*recent)
 if family=='volume_clustering_state':
  volumes=np.log(v[-n:]+1);x=volumes[:-1];y=volumes[1:]
  correlation=np.corrcoef(x,y)[0,1] if min(x.std(),y.std())>0 else 0.
  return float((correlation-.3)*recent)
 if family=='illiquidity_regime':
  impact=np.abs(a)/(v[-n:]*c[-n:]+1)
  return float((np.median(impact[:-1])-impact[-1])*recent)
 if family=='volume_clock_momentum':
  volumes=v[-n:];half=volumes.sum()/2
  index=int(np.searchsorted(np.cumsum(volumes),half))
  return float(math.log(c[-1]/c[-n+min(index,n-1)]))
 if family=='volume_concentration_state':
  volumes=np.sort(v[-n:]);total=volumes.sum()
  gini=2*np.dot(np.arange(1,n+1),volumes)/(n*total+eps)-(n+1)/n
  return float((.35-gini)*recent)
 if family=='range_variance_disagreement':
  parkinson=np.mean(np.log(h[-n:]/l[-n:])**2)/(4*math.log(2))
  ratio=parkinson/(np.mean(a*a)+eps)
  return float((ratio-1)*recent)
 if family=='range_synchronization':
  up=np.diff(h[-n-1:]);down=np.diff(l[-n-1:])
  correlation=np.corrcoef(up,down)[0,1] if min(up.std(),down.std())>0 else 0.
  return float(correlation*(up.mean()+down.mean()))
 if family=='candle_overlap_state':
  overlap=np.maximum(0,np.minimum(h[-n:],h[-n-1:-1])-np.maximum(l[-n:],l[-n-1:-1]))
  full=np.maximum(h[-n:],h[-n-1:-1])-np.minimum(l[-n:],l[-n-1:-1])
  ratio=np.mean(overlap/(full+eps))
  return float((.5-ratio)*recent)
 if family=='compression_state':
  ranges=h[-n:]-l[-n:]
  return float((ranges.mean()/(ranges[-3:].mean()+eps)-1)*recent)
 if family=='failed_extension':
  if c[-2]>c[-3] and h[-1]<=h[-2]:return float(min(c[-1]-c[-2],0.))
  if c[-2]<c[-3] and l[-1]>=l[-2]:return float(max(c[-1]-c[-2],0.))
  return 0.
 if family=='lagged_sequence_pressure':
  direction=0;count=0
  for i in range(4,len(c)):
   new=1 if c[i]>c[i-4] else -1 if c[i]<c[i-4] else 0
   count=count+1 if new==direction else 1;direction=new
  return float(direction*count*(1 if count<9 else -1))
 if family=='path_efficiency_state':
  changes=np.diff(c[-n-1:]);efficiency=abs(changes.sum())/(abs(changes).sum()+eps)
  return float((efficiency-.3)*recent)
 if family=='forecast_innovation_fade':
  history=r[-n-2:];x=np.array([[1,history[i-1],history[i-2]] for i in range(2,len(history)-1)])
  target=history[2:-1]
  beta=np.linalg.lstsq(x,target,rcond=None)[0]
  prediction=float(np.dot([1,history[-2],history[-3]],beta))
  return float(prediction-history[-1])
 if family=='nearest_neighbor_forecast':
  history=r[-n-2:];states=np.array([[history[i-1],history[i]] for i in range(1,len(history)-1)])
  targets=history[2:];current=history[-2:]
  indices=np.argsort(np.sum((states-current)**2,axis=1))[:max(2,int(math.sqrt(n)))]
  return float(np.mean(targets[indices]))
 if family=='hour_conditioned_return':
  current=int(rows[-1]['open_time_ms'])//3600000%24
  values=[math.log(rows[i+1]['close']/rows[i]['close']) for i in range(len(rows)-1) if int(rows[i]['open_time_ms'])//3600000%24==current]
  return float(np.mean(values)) if len(values)>=3 else 0.
 if family=='close_location_reclaim':
  location=(2*c[-n:]-h[-n:]-l[-n:])/(h[-n:]-l[-n:]+eps)
  return float((location[-1]-np.median(location[:-1]))*(c[-1]/c[-2]-1))
 if family=='two_bar_midpoint':
  midpoint=(o[-3]+c[-3])/2
  if c[-3]<o[-3] and c[-2]<o[-2] and o[-1]<midpoint<c[-1]:return 1.
  if c[-3]>o[-3] and c[-2]>o[-2] and o[-1]>midpoint>c[-1]:return -1.
  return 0.
 if family=='three_drive_exhaustion':
  ranges=h[-3:]-l[-3:]
  if l[-3]>l[-2]>l[-1] and ranges[0]>ranges[1]>ranges[2]:return 1.
  if h[-3]<h[-2]<h[-1] and ranges[0]>ranges[1]>ranges[2]:return -1.
  return 0.
 if family=='range_break_retest':
  upper=h[-n-2:-2].max();lower=l[-n-2:-2].min()
  if c[-2]>upper and l[-1]<=upper<c[-1]:return 1.
  if c[-2]<lower and h[-1]>=lower>c[-1]:return -1.
  return 0.
 if family=='price_volume_divergence':
  flows=np.cumsum(v[-n:]*a)
  if c[-1]<c[-n:-1].min() and flows[-1]>flows[:-1].min():return 1.
  if c[-1]>c[-n:-1].max() and flows[-1]<flows[:-1].max():return -1.
  return 0.
 if family=='dry_pullback_release':
  mean=c[-n:].mean()
  if c[-1]>mean and c[-2]<o[-2] and v[-2]<.7*v[-n:].mean() and c[-1]>h[-2]:return 1.
  if c[-1]<mean and c[-2]>o[-2] and v[-2]<.7*v[-n:].mean() and c[-1]<l[-2]:return -1.
  return 0.
 if family=='effort_no_progress':
  if v[-2]>1.5*v[-n:].mean() and h[-2]-l[-2]<(h[-n:]-l[-n:]).mean():
   return float(c[-1]-c[-2])
  return 0.
 if family=='prior_peak_recovery':
  peak=np.max(c[-n:]);bottom=np.min(c[-n:]);middle=(peak+bottom)/2
  return float((c[-1]-middle)/(peak-bottom+eps)*(recent-(r[-n:-3].mean()*3)))
 if family=='body_dispersion_state':
  body=(c[-n:]-o[-n:])/(h[-n:]-l[-n:]+eps)
  return float((.25-body.std())*body[-3:].sum())
 if family=='turning_point_balance':
  changes=np.diff(c[-n:]);turns=np.sign(changes[1:])-np.sign(changes[:-1])
  return float(np.sum(turns*np.arange(1,len(turns)+1)))
 raise ValueError(family)
class StreamingSignals:
 def __init__(self,config):
  self.family=config['family'];self.params=config['params']
  self.rows=deque(maxlen=self.params['window']+5);self.magnitudes=deque(maxlen=96);self.atr=None
 def update(self,row):
  previous=self.rows[-1]['close'] if self.rows else row['open']
  tr=max(row['high']-row['low'],abs(row['high']-previous),abs(row['low']-previous))
  self.atr=tr if self.atr is None else (13*self.atr+tr)/14
  self.rows.append(row);value=score(self.family,list(self.rows),self.params['window']) if len(self.rows)==self.rows.maxlen else float('nan')
  finite=[x for x in self.magnitudes if math.isfinite(x)]
  threshold=float(np.median(finite))*self.params['cutoff'] if len(finite)==96 else float('nan')
  self.magnitudes.append(abs(value))
  eligible=row['open_time_ms']//3600000%self.params['interval']==self.params['phase']
  signed=value*self.params['polarity'] if eligible and math.isfinite(value) and math.isfinite(threshold) and abs(value)>threshold else 0.
  return (signed>0,signed<0,False,False),self.atr

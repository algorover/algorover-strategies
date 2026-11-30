"""Incremental adapter for eight frozen A hypotheses. Signals only, no orders."""
from collections import deque
from math import log,nan,isfinite
import numpy as np

FAMILIES={'ar1_forecast','prior_day_range_failure','drawdown_recovery','session_open_failure','volume_climax_failure','volume_price_correlation','autocorrelation_switch','pvt_signal'}
def cross(a,b,previous_a,previous_b):return a>b and previous_a<=previous_b
def corr(x,y):
 if not np.isfinite(x).all() or not np.isfinite(y).all():return nan
 a=x-x.mean();b=y-y.mean();den=np.sqrt(np.dot(a,a)*np.dot(b,b));return float(np.dot(a,b)/den) if den>0 else nan

class RollingSum:
 """Preserve pandas 2.3.3 rolling-sum roundoff, including zero-cross boundary cases.

 Reference: pandas/_libs/window/aggregations.pyx roll_sum (BSD-3-Clause).
 Independent add/remove compensators remain stateful across the full stream.
 """
 def __init__(self,n):
  self.n=n;self.q=deque();self.total=0.;self.add_error=0.;self.remove_error=0.;self.count=0;self.last=nan;self.same=0
 def update(self,value):
  if len(self.q)==self.n:
   old=self.q.popleft()
   if isfinite(old):
    self.count-=1;y=-old-self.remove_error;t=self.total+y;self.remove_error=(t-self.total)-y;self.total=t
  self.q.append(value)
  if isfinite(value):
   self.count+=1;y=value-self.add_error;t=self.total+y;self.add_error=(t-self.total)-y;self.total=t
   self.same=self.same+1 if value==self.last else 1;self.last=value
  return (self.last*self.count if self.same>=self.count else self.total) if self.count>=self.n else nan

class StreamingSignals:
 def __init__(self,cfg):
  if cfg['family'] not in FAMILIES or cfg['params'] not in ({'n':16},{'n':32}):raise ValueError('Unsupported frozen A configuration')
  if cfg['trend_sma'] not in (0,200):raise ValueError('Unsupported SMA')
  self.cfg=cfg;self.n=cfg['params']['n'];self.rows=deque(maxlen=205);self.returns=deque(maxlen=self.n+2);self.drawdowns=deque(maxlen=self.n)
  self.i=-1;self.atr=nan;self.a=nan;self.threshold=nan;self.pvt=0.;self.pvt_ema=nan
  self.return_sum3=RollingSum(3)
  self.day=None;self.day_high=self.day_low=self.day_open=nan;self.previous_day_high=self.previous_day_low=nan;self.old_anchor=self.old_low=self.old_high=nan
 def update(self,row):
  self.i+=1;n=self.n;f=self.cfg['family'];c=float(row['close']);h=float(row['high']);l=float(row['low']);v=float(row['volume'])
  prior=self.rows[-1] if self.rows else None;pc=float(prior['close']) if prior else nan
  tr=max(h-l,abs(h-pc),abs(l-pc)) if prior else h-l;self.atr=tr if self.i==0 else (1-1/14)*self.atr+tr/14
  current_return=float(np.log(c/pc)) if prior else nan;self.returns.append(current_return);sum3=self.return_sum3.update(current_return);self.rows.append(dict(row));rows=list(self.rows);r=np.asarray(self.returns,dtype=float)
  a=threshold=nan;le=se=lx=sx=False;own_exit=False
  if f=='pvt_signal':
   self.pvt+=(c/pc-1)*v if prior else 0.
   alpha=2/(n+1);self.pvt_ema=self.pvt if self.i==0 else (1-alpha)*self.pvt_ema+alpha*self.pvt
   if self.i>=n-1:a=self.pvt-self.pvt_ema
   le=cross(a,0,self.a,0);se=cross(-a,0,-self.a,0)
  elif f=='ar1_forecast':
   if len(r)>=n+2 and np.isfinite(r).all():
    y=r[-n-1:-1];x=r[-n-2:-2];center=x-x.mean();den=np.dot(center,center)
    if den>0:
     beta=np.dot(y-y.mean(),center)/den;alpha=y.mean()-beta*x.mean();a=alpha+beta*r[-1];threshold=.15*np.std(y,ddof=0)
   le=cross(a,threshold,self.a,self.threshold);se=cross(-a,threshold,-self.a,self.threshold)
  elif f=='autocorrelation_switch':
   if len(r)>=n+2:
    ac=corr(r[-n-1:-1],r[-n-2:-2]);a=sum3
    le=(ac>.2 and cross(a,0,self.a,0)) or (ac<-.2 and cross(-a,0,-self.a,0))
    se=(ac>.2 and cross(-a,0,-self.a,0)) or (ac<-.2 and cross(a,0,self.a,0))
  elif f=='volume_price_correlation':
   if len(rows)>=n+1:
    vols=np.asarray([q['volume'] for q in rows[-n-1:]],dtype=float)
    with np.errstate(divide='ignore',invalid='ignore'):changes=vols[1:]/vols[:-1]-1
    a=corr(r[-n:],changes)
   le=cross(a,.3,self.a,.3);se=cross(-a,.3,-self.a,.3);lx=cross(-a,0,-self.a,0);sx=cross(a,0,self.a,0);own_exit=True
  elif f=='volume_climax_failure':
   if len(rows)>=n+2:
    prev=rows[-2];hist=rows[-n-2:-2];vol=sum(q['volume'] for q in hist)/n
    le=prev['volume']>2*vol and prev['low']<min(q['low'] for q in hist) and c>prev['high']
    se=prev['volume']>2*vol and prev['high']>max(q['high'] for q in hist) and c<prev['low']
  elif f=='drawdown_recovery':
   if len(rows)>=n:a=c/max(q['close'] for q in rows[-n:])-1
   earlier_min=min(self.drawdowns) if len(self.drawdowns)==n and all(isfinite(x) for x in self.drawdowns) else nan
   le=cross(a,-.005,self.a,-.005) and earlier_min<-.02;se=cross(-a,.02,-self.a,.02);self.drawdowns.append(a)
  elif f in ('prior_day_range_failure','session_open_failure'):
   day=int(row['open_time_ms'])//86400000
   if day!=self.day:
    self.previous_day_high=self.day_high;self.previous_day_low=self.day_low;self.day=day;self.day_high=h;self.day_low=l;self.day_open=float(row['open'])
   else:self.day_high=max(self.day_high,h);self.day_low=min(self.day_low,l)
   if f=='prior_day_range_failure':
    dl=self.previous_day_low;dh=self.previous_day_high;le=l<dl and cross(c,dl,pc,self.old_low);se=h>dh and cross(dh,c,self.old_high,pc)
   elif len(rows)>=n:
    anchor=self.day_open;span=sum(q['high']-q['low'] for q in rows[-n:])/n
    le=l<anchor-.5*span and cross(c,anchor,pc,self.old_anchor);se=h>anchor+.5*span and cross(anchor,c,self.old_anchor,pc)
   self.old_low=self.previous_day_low;self.old_high=self.previous_day_high;self.old_anchor=self.day_open
  self.a=a;self.threshold=threshold
  if le and se:le=se=False
  if not own_exit:lx=se;sx=le
  if self.i<max(3*n,64):le=se=lx=sx=False
  # Match shared runner: opposing entries force exits before trend-entry filtering.
  lx=lx or se;sx=sx or le
  if self.cfg['trend_sma']:
   ma=sum(q['close'] for q in rows[-200:])/200 if len(rows)>=200 else nan;le=le and c>ma;se=se and c<ma
  return (bool(le),bool(se),bool(lx),bool(sx)),self.atr if self.i>=13 else nan

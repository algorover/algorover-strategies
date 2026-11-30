"""Bounded streaming implementation of frozen B candidate equations."""
from collections import deque
from math import isfinite, nan, log
import numpy as np

FAMILIES={'center_gravity_turn','qstick_body_consensus','obv_relative_break','quiet_volume_return','volatility_release_direction','kurtosis_shock_recovery','duration_pressure_flip'}
class StreamingSignals:
 def __init__(self,cfg):
  if cfg['family'] not in FAMILIES or cfg['params'] not in ({'n':10},{'n':20}):raise ValueError('Unsupported frozen B parameters')
  if cfg['trend_sma'] not in (0,200):raise ValueError('Unsupported SMA')
  self.cfg=cfg;self.n=cfg['params']['n'];self.rows=deque(maxlen=205);self.ret=deque(maxlen=self.n+2);self.vols=deque(maxlen=self.n+2);self.runs=deque(maxlen=self.n);self.run=0;self.sign=0;self.i=-1;self.atr=nan;self.a=self.aa=self.threshold=nan
 def update(self,row):
  n=self.n;self.i+=1;c=float(row['close']);h=float(row['high']);l=float(row['low']);prior=self.rows[-1] if self.rows else None
  tr=max(h-l,abs(h-prior['close']),abs(l-prior['close'])) if prior else h-l
  self.atr=tr if self.i==0 else (1-1/14)*self.atr+tr/14
  r=log(c/prior['close']) if prior else nan;self.ret.append(r);self.rows.append(row)
  rows=list(self.rows);rr=np.array(self.ret);a=threshold=nan;le=se=False;f=self.cfg['family'];old=self.a
  def cross(x,y,px,py):return x>y and px<=py
  if f=='center_gravity_turn':
   if len(rows)>=n:
    x=np.array([(q['high']+q['low'])/2 for q in rows[-n:]]);a=-np.dot(x,np.arange(n,0,-1))/x.sum()
   le=cross(a,old,old,self.aa);se=cross(old,a,self.aa,old)
  elif f=='qstick_body_consensus':
   if len(rows)>=n:a=np.mean([q['close']-q['open'] for q in rows[-n:]])
   le=cross(a,0,old,0);se=cross(-a,0,-old,0)
  elif f=='obv_relative_break':
   if len(rows)>=n+1:
    q=rows[-n-1:];a=sum(np.sign(q[j]['close']-q[j-1]['close'])*q[j]['volume'] for j in range(1,n+1));threshold=.2*sum(x['volume'] for x in q[:-1])
   le=cross(a,threshold,old,self.threshold) and r>0;se=cross(-a,threshold,-old,self.threshold) and r<0
  elif f=='quiet_volume_return':
   if len(rows)>=n+1:
    q=rows[-n-1:];a=sum(log(q[j]['close']/q[j-1]['close']) if q[j]['volume']<q[j-1]['volume'] else 0 for j in range(1,n+1))
   elif len(rows)==n:a=sum(log(rows[j]['close']/rows[j-1]['close']) if rows[j]['volume']<rows[j-1]['volume'] else 0 for j in range(1,n))
   le=cross(a,0,old,0);se=cross(-a,0,-old,0)
  elif f=='volatility_release_direction':
   a=float(np.std(rr[-n:])) if len(rr)>=n and np.isfinite(rr[-n:]).all() else nan
   threshold=float(np.median(list(self.vols)[-n:])) if len(self.vols)>=n else nan
   release=cross(a,threshold,old,self.threshold);le=release and rr[-n:].sum()>0;se=release and rr[-n:].sum()<0;self.vols.append(a)
  elif f=='kurtosis_shock_recovery':
   if len(rr)>=n+2 and np.isfinite(rr).all():
    x=rr[-n-1:-1];z=x-x.mean();m2=np.mean(z*z);k=((n*n-1)*np.mean(z**4)/(m2*m2)-3*(n-1)**2)/((n-2)*(n-3)) if m2>0 else -3
    sd=np.std(rr[-n-2:-2]);le=k>3 and rr[-2]<-2*sd and r>0;se=k>3 and rr[-2]>2*sd and r<0
  elif f=='duration_pressure_flip':
   sign=int(np.sign(r)) if isfinite(r) else 0
   self.run=min(n,abs(self.run)+1)*sign if sign and sign==self.sign else sign;self.sign=sign;self.runs.append(self.run)
   a=float(np.mean(self.runs)) if len(self.runs)>=n else nan;le=cross(a,0,old,0);se=cross(-a,0,-old,0)
  self.aa=old;self.a=a;self.threshold=threshold
  if self.i<3*n+5:le=se=False
  lx=se;sx=le
  if self.cfg['trend_sma']:
   ma=sum(q['close'] for q in rows[-200:])/200 if len(rows)>=200 else nan;le=le and c>ma;se=se and c<ma
  return (bool(le),bool(se),bool(lx),bool(sx)),self.atr if self.i>=13 else nan

from math import log
def direction(f,rows):
 c=[r['close'] for r in rows];h=[r['high'] for r in rows];l=[r['low'] for r in rows];v=[r['volume'] for r in rows];o=[r['open'] for r in rows]
 z=[log(y/x) for x,y in zip(c,c[1:])];n=len(z);mid=n//2
 if f=='upside_capture':return sum(x*x for x in z if x>0)-sum(x*x for x in z if x<0)
 if f=='impact_asymmetry':return sum(x/max(q,1) for x,q in zip(z,v[1:]))
 if f=='range_location_skew':return sum((2*p-a-b)/max(a-b,1e-12) for p,a,b in zip(c,h,l))
 if f=='high_low_lead':return (h.index(max(h))-l.index(min(l)))/n
 if f=='turnover_centroid':
  w=[a*b for a,b in zip(c,v)];return c[-1]-sum(a*b for a,b in zip(c,w))/max(sum(w),1e-12)
 if f=='drawdown_duration':
  high=low=c[0];under=over=0
  for p in c[1:]:
   under=under+1 if p<high else 0;over=over+1 if p>low else 0;high=max(high,p);low=min(low,p)
  return over-under
 if f=='variance_impulse':return sum(z[mid:])*(sum(x*x for x in z[mid:])-sum(x*x for x in z[:mid]))
 if f=='wick_absorption':return sum((min(a,b)-d-u+max(a,b))*q for a,b,u,d,q in zip(o,c,h,l,v))
 if f=='overnight_continuation':return z[0]*sum(z[1:])*sum(z[1:])
 if f=='volume_peak_anchor':return c[-1]-c[v.index(max(v))]
 if f=='return_persistence':return sum((a+b) for a,b in zip(z,z[1:]) if a*b>0)
 if f=='path_curvature':return sum(z[mid:])-sum(z[:mid])
 if f=='inside_outside_pressure':return sum((b-a) for a,b,u,d,pu,pd in zip(o[1:],c[1:],h[1:],l[1:],h,l) if u>pu and d<pd)
 if f=='signed_range_expansion':return sum((b-a)*(u-d) for a,b,u,d in zip(o,c,h,l))
 if f=='jump_remainder':return sum(z)-max(z,key=abs)
 if f=='gap_fill_bias':return sum((b-a) for a,b,p in zip(o[1:],c[1:],c) if (a-p)*(b-a)<0)
 if f=='close_median_shift':return sorted(c[mid:])[len(c[mid:])//2]-sorted(c[:mid])[mid//2]
 if f=='return_order':return sum((b>a)-(b<a) for i,a in enumerate(c) for b in c[i+1:])
 raise ValueError(f)

from collections import deque
class StreamingSignals:
 def __init__(self,cfg):
  self.family=cfg['family'];self.p=cfg['params'];self.rows=deque(maxlen=self.p['window']+1);self.atr=0
 def update(self,row):
  prev=self.rows[-1]['close'] if self.rows else row['open']
  tr=max(row['high']-row['low'],abs(row['high']-prev),abs(row['low']-prev))
  self.atr=tr if not self.rows else (13*self.atr+tr)/14
  self.rows.append(row)
  bar=int(row['open_time_ms'])//3600000
  score=0
  if len(self.rows)==self.rows.maxlen and bar%self.p['interval']==self.p['phase']:score=self.p['polarity']*direction(self.family,list(self.rows))
  return (score>0,score<0,False,False),self.atr

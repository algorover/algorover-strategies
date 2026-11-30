from .execution import BaseStrategy,BaseConfig
from .signals import CrossSignals
class ResearchConfig(BaseConfig,frozen=True,kw_only=True):pass
class ResearchStrategy(BaseStrategy):
 def __init__(self,config):
  super().__init__(config)
  self.cross=CrossSignals(config.family,config.signal_parameters,len(self.sleeves))
  self.pending={};self.pending_ts=None
 def on_bar(self,bar):
  sid=bar.bar_type.instrument_id
  if sid not in self.sleeves or bar.bar_type!=self.sleeves[sid].bar_type:return
  try:
   if self.pending and bar.ts_event!=self.pending_ts:raise ValueError('Incomplete synchronized cross-sectional batch')
   if sid in self.pending:raise ValueError('Duplicate cross-sectional bar')
   self.pending_ts=bar.ts_event;self.pending[sid]=bar
   if len(self.pending)!=len(self.sleeves):return
   ids=list(self.sleeves);bars=[self.pending[i] for i in ids]
   rows=[dict(**{k:float(getattr(b,k)) for k in ('open','high','low','close','volume')},open_time_ms=b.ts_event//1000000-self.config.bar_minutes*60000) for b in bars]
   decisions=self.cross.update(rows)
   if any(d[0][0] or d[0][1] for d in decisions):
    self.audit.setdefault('cross_batches',[]).append(dict(timestamp_ns=bar.ts_event,long=[str(ids[i]) for i,d in enumerate(decisions) if d[0][0]],short=[str(ids[i]) for i,d in enumerate(decisions) if d[0][1]]))
   for sid,b,d in zip(ids,bars,decisions):
    sleeve=self.sleeves[sid];sleeve.stream.value=d;self._bar(sleeve,b)
   self.pending={};self.pending_ts=None
  except Exception as exc:
   for sleeve in self.sleeves.values():self._fail(sleeve,'cross-sectional bar: '+str(exc))

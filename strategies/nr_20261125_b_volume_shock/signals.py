"""Measure volume-weighted directional returns as a bounded shock oscillator."""
from collections import deque


class SignalState:
    def __init__(self, lookback, atr_length, trend_length=48):
        self.lookback,self.atr_length=lookback,atr_length
        self.trend_length,self.trend=trend_length,None
        self.previous_close=self.previous_deviation=self.atr=None
        self.count=0
        self.returns=deque(maxlen=lookback)

    def advance(self, high, low, close, volume):
        self.trend=close if self.trend is None else self.trend+2/(self.trend_length+1)*(close-self.trend)
        tr=high-low if self.previous_close is None else max(high-low,abs(high-self.previous_close),abs(low-self.previous_close))
        self.atr=tr if self.atr is None else self.atr+(tr-self.atr)/self.atr_length
        current=None
        if self.count>=self.lookback and self.count>=self.atr_length and self.atr>0:

            change=(close-self.previous_close)/self.previous_close if self.previous_close > 0 else 0.0
            observations=(list(self.returns)+[(change,volume)])[-self.lookback:]
            magnitude=sum(abs(r)*v for r,v in observations)
            current=-sum(r*v for r,v in observations)/magnitude if magnitude>0 else 0.0
        if self.previous_close is not None and self.previous_close > 0:
            self.returns.append(((close-self.previous_close)/self.previous_close,volume))
        self.previous_close=close
        self.count+=1
        if current is None:
            return None
        previous=self.previous_deviation
        self.previous_deviation=current
        return previous,current,self.atr

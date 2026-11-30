"""Trades directional acceleration when short-horizon realized volatility expands."""
from collections import deque


class SignalState:
    def __init__(self, lookback, atr_length, trend_length=48):
        self.lookback,self.atr_length=lookback,atr_length
        self.trend_length,self.trend=trend_length,None
        self.previous_close=self.previous_deviation=self.atr=None
        self.count=0
        self.closes=deque(maxlen=lookback)

    def advance(self, high, low, close):
        self.trend=close if self.trend is None else self.trend+2/(self.trend_length+1)*(close-self.trend)
        tr=high-low if self.previous_close is None else max(high-low,abs(high-self.previous_close),abs(low-self.previous_close))
        self.atr=tr if self.atr is None else self.atr+(tr-self.atr)/self.atr_length
        current=None
        if len(self.closes)==self.lookback and self.count>=self.atr_length and self.atr>0:

            path=list(self.closes)+[close]
            changes=[b-a for a,b in zip(path,path[1:])]
            slow=sum(x*x for x in changes)/len(changes)
            recent=changes[-3:]
            fast=sum(x*x for x in recent)/len(recent)
            current=sum(recent)/(slow*len(recent))**.5 if slow>0 and fast>1.5*slow else 0.0
        self.closes.append(close)
        self.previous_close=close
        self.count+=1
        if current is None:
            return None
        previous=self.previous_deviation
        self.previous_deviation=current
        return previous,current,self.atr

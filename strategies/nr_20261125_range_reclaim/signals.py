"""Trades a completed-bar rejection beyond a prior high-low range."""
from collections import deque


class SignalState:
    def __init__(self, lookback, atr_length, trend_length=48):
        self.lookback,self.atr_length=lookback,atr_length
        self.trend_length,self.trend=trend_length,None
        self.previous_close=self.previous_deviation=self.atr=None
        self.count=0
        self.highs=deque(maxlen=lookback)
        self.lows=deque(maxlen=lookback)

    def advance(self, high, low, close):
        self.trend=close if self.trend is None else self.trend+2/(self.trend_length+1)*(close-self.trend)
        tr=high-low if self.previous_close is None else max(high-low,abs(high-self.previous_close),abs(low-self.previous_close))
        self.atr=tr if self.atr is None else self.atr+(tr-self.atr)/self.atr_length
        current=None
        if self.count>=self.lookback and self.count>=self.atr_length and self.atr>0:

            upper=max(self.highs)
            lower=min(self.lows)
            current=0.0
            if upper-lower >= 2*self.atr:
                if high > upper and close < upper:
                    current=-1.0
                elif low < lower and close > lower:
                    current=1.0

        self.highs.append(high)
        self.lows.append(low)
        self.previous_close=close
        self.count+=1
        if current is None:
            return None
        previous=self.previous_deviation
        self.previous_deviation=current
        return previous,current,self.atr

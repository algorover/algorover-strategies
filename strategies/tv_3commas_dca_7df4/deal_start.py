from __future__ import annotations

from collections import deque

from strategies.tv_3commas_dca_7df4.technical_ratings import TechnicalRatingsEngine


class Rsi7DealStart:
  """Pine ``rsi_signal()`` for the deal-start RSI-7 mode."""

  def __init__(self, *, threshold: float, is_long: bool) -> None:
    self.threshold = threshold
    self.is_long = is_long
    self._closes: deque[float] = deque(maxlen=32)
    self._gains: deque[float] = deque(maxlen=8)
    self._losses: deque[float] = deque(maxlen=8)
    self._prev_close: float | None = None
    self._avg_gain: float | None = None
    self._avg_loss: float | None = None

  def update(self, close: float) -> tuple[bool, float] | None:
    self._closes.append(close)
    if self._prev_close is None:
      self._prev_close = close
      return None
    change = close - self._prev_close
    self._prev_close = close
    gain = max(change, 0.0)
    loss = max(-change, 0.0)
    if self._avg_gain is None:
      self._gains.append(gain)
      self._losses.append(loss)
      if len(self._gains) < 7:
        return None
      self._avg_gain = sum(self._gains) / 7.0
      self._avg_loss = sum(self._losses) / 7.0
    else:
      self._avg_gain = (self._avg_gain * 6.0 + gain) / 7.0
      self._avg_loss = (self._avg_loss * 6.0 + loss) / 7.0
    if self._avg_loss == 0.0:
      rsi = 100.0
    else:
      rs = self._avg_gain / self._avg_loss
      rsi = 100.0 - 100.0 / (1.0 + rs)
    if self.is_long:
      return rsi < self.threshold, close
    return rsi > self.threshold, close

  def reset(self) -> None:
    self._closes.clear()
    self._gains.clear()
    self._losses.clear()
    self._prev_close = None
    self._avg_gain = None
    self._avg_loss = None


class DealStartEngine:
  """Evaluate Start ASAP / RSI-7 / TV presets on a single bar stream."""

  def __init__(
    self,
    *,
    mode: str,
    is_long: bool,
    rsi_threshold: float,
    technical_strength: str,
  ) -> None:
    if mode not in {"Start ASAP", "RSI-7", "TV presets"}:
      raise ValueError(f"Unsupported deal start mode: {mode}")
    self.mode = mode
    self.is_long = is_long
    self._rsi = Rsi7DealStart(threshold=rsi_threshold, is_long=is_long)
    self._tv = TechnicalRatingsEngine(is_long=is_long, strength=technical_strength)
    self.latest_condition = False
    self.latest_bo_level = 0.0

  def update_bar(self, o: float, h: float, l: float, c: float, v: float) -> None:
    if self.mode == "Start ASAP":
      self.latest_condition = True
      self.latest_bo_level = c
      return
    if self.mode == "RSI-7":
      out = self._rsi.update(c)
      if out is None:
        return
      self.latest_condition, self.latest_bo_level = out
      return
    out = self._tv.update(o, h, l, c, v)
    if out is None:
      return
    self.latest_condition, self.latest_bo_level = out

  def snapshot(self) -> tuple[bool, float]:
    return self.latest_condition, self.latest_bo_level

  def reset(self) -> None:
    self.latest_condition = False
    self.latest_bo_level = 0.0
    self._rsi.reset()
    self._tv.reset()

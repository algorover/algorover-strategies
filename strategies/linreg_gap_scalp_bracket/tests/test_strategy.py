import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.linreg_gap_scalp_bracket import LinregGapScalpBracket, LinregGapScalpBracketConfig


def _bar(close: float, ts: int) -> Bar:
  bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL")
  return Bar(
    bar_type=bar_type,
    open=Price.from_str(f"{close:.2f}"),
    high=Price.from_str(f"{close + 10:.2f}"),
    low=Price.from_str(f"{close - 10:.2f}"),
    close=Price.from_str(f"{close:.2f}"),
    volume=Quantity.from_str("100.0"),
    ts_event=ts,
    ts_init=ts,
  )


class PackageTests(unittest.TestCase):
  def test_config_constructs(self):
    config = LinregGapScalpBracketConfig(
      instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
      bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
    )
    self.assertEqual(config.linreg_length, 14)

  def test_advance_synthetic_bars(self):
    strategy = LinregGapScalpBracket(
      LinregGapScalpBracketConfig(
        instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
        bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
      ),
    )
    price = 100000.0
    for i in range(20):
      strategy._advance(_bar(price + (i % 5 - 2) * 100.0, i + 1), trade=False)


if __name__ == "__main__":
  unittest.main()

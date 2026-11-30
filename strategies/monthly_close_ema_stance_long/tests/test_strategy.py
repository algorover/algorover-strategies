import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.monthly_close_ema_stance_long import MonthlyCloseEmaStanceLong
from strategies.monthly_close_ema_stance_long import MonthlyCloseEmaStanceLongConfig
from strategies.monthly_close_ema_stance_long.strategy import _pine_ema

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar(close: float, index: int, month: int = 1) -> Bar:
  ts = int(datetime(2024, month, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
  ts += index * 86_400_000_000_000
  px = Price.from_str(f"{close:.2f}")
  return Bar(
    bar_type=BAR_TYPE,
    open=px,
    high=Price.from_str(f"{close + 100:.2f}"),
    low=Price.from_str(f"{close - 100:.2f}"),
    close=px,
    volume=Quantity.from_str("10.000"),
    ts_event=ts,
    ts_init=ts,
  )


class PackageTests(unittest.TestCase):
  def test_pine_ema_seed(self) -> None:
    self.assertAlmostEqual(_pine_ema([1.0, 2.0, 3.0, 4.0], 2), 3.5)

  def test_config_constructs(self) -> None:
    config = MonthlyCloseEmaStanceLongConfig(
      instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
      bar_type=BAR_TYPE,
    )
    self.assertEqual(MonthlyCloseEmaStanceLong(config).config.ma_period, 8)

  def test_advance_smoke(self) -> None:
    strategy = MonthlyCloseEmaStanceLong(
      MonthlyCloseEmaStanceLongConfig(
        instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
        bar_type=BAR_TYPE,
        ma_period=3,
      ),
    )
    for month in range(1, 5):
      for i in range(5):
        strategy._advance(_bar(50000.0 + month * 100 + i, i, month=month), trade=False)


if __name__ == "__main__":
  unittest.main()

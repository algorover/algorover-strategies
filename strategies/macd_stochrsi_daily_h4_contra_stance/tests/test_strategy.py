import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.macd_stochrsi_daily_h4_contra_stance import (
    MacdStochrsiDailyH4ContraStance,
    MacdStochrsiDailyH4ContraStanceConfig,
)


def _bar(spec: str, close: float, ts: int) -> Bar:
    bar_type = BarType.from_str(f"BTCUSDT-PERP.BINANCE-{spec}")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 1:.2f}"),
        low=Price.from_str(f"{close - 1:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = MacdStochrsiDailyH4ContraStanceConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = MacdStochrsiDailyH4ContraStance(config)
        self.assertEqual(strategy.config.macd_fast, 12)

    def test_advance_synthetic_bars(self) -> None:
        config = MacdStochrsiDailyH4ContraStanceConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = MacdStochrsiDailyH4ContraStance(config)
        for i in range(80):
            strategy._update_tf(strategy._daily, _bar("1-DAY-LAST-EXTERNAL", 100.0 + i * 0.5, i))
            strategy._update_tf(strategy._h4, _bar("4-HOUR-LAST-EXTERNAL", 100.0 + i * 0.3, i))
            strategy._on_signal(_bar("1-HOUR-LAST-EXTERNAL", 100.0 + i * 0.1, i), trade=False)


if __name__ == "__main__":
    unittest.main()

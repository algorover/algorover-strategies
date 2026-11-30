import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.detrend_dema_macd_cross_flip import DetrendDemaMacdCrossFlip, DetrendDemaMacdCrossFlipConfig

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _make_bar(close: float, *, index: int) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 86_400_000_000_000
    spread = close * 0.01
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close - spread:.2f}"),
        high=Price.from_str(f"{close + spread:.2f}"),
        low=Price.from_str(f"{close - spread:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = DetrendDemaMacdCrossFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = DetrendDemaMacdCrossFlip(config)
        self.assertEqual(strategy.config.detrend_ema_period, 9)

    def test_advance_warmup_path(self) -> None:
        config = DetrendDemaMacdCrossFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            detrend_ema_period= 5,
            macd_fast= 3,
            macd_slow= 6,
            macd_signal= 3,
        )
        strategy = DetrendDemaMacdCrossFlip(config)
        price = 90000.0
        for index in range(30):
            result = strategy._advance(price, trade=False)
            self.assertIsNone(result)
            price += 600.0
        result = strategy._advance(price, trade=True)
        self.assertIsNotNone(result)
        assert result is not None
        self.assertIsInstance(result[0], bool)


if __name__ == "__main__":
    unittest.main()

from types import SimpleNamespace
from unittest.mock import Mock


def test_holding_exit_precedes_pending_and_unready_macd():
    obj=SimpleNamespace(config=SimpleNamespace(instrument_id='id',max_hold_bars=30),
        signal_bar_type='bar',instrument=object(),_advance=Mock(return_value=None),_held_bars=29,
        portfolio=SimpleNamespace(is_flat=lambda _:False),cancel_all_orders=Mock(),close_all_positions=Mock(),
        _has_pending=lambda:True,_enter=Mock())
    obj._holding_limit_reached=lambda:DetrendDemaMacdCrossFlip._holding_limit_reached(obj)
    DetrendDemaMacdCrossFlip.on_bar(obj,SimpleNamespace(bar_type='bar',close=SimpleNamespace(as_double=lambda:100)))
    obj.close_all_positions.assert_called_once_with('id',reduce_only=True)
    obj._enter.assert_not_called()

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.dual_timeframe_supertrend_tracking import (
    DualTimeframeSupertrendTracking,
    DualTimeframeSupertrendTrackingConfig,
)
from strategies.dual_timeframe_supertrend_tracking.strategy import _SupertrendState


def _bar(close: float, high: float, low: float, ts: int) -> Bar:
    return Bar(
        bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = DualTimeframeSupertrendTrackingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
            factor=1.0,
            atr_period=1,
            take_profit_ticks=500,
            stop_loss_ticks=400,
        )
        strategy = DualTimeframeSupertrendTracking(config)
        self.assertEqual(float(strategy.config.factor), 1.0)
        self.assertEqual(int(strategy.config.atr_period), 1)
        self.assertEqual(int(strategy.config.take_profit_ticks), 500)
        self.assertEqual(int(strategy.config.stop_loss_ticks), 400)

    def test_supertrend_reverses_in_both_directions(self) -> None:
        state = _SupertrendState(1.0)
        self.assertEqual(state.update(101.0, 99.0, 100.0, 2.0), (1, 1))
        self.assertEqual(state.update(98.0, 96.0, 96.0, 2.0), (1, -1))
        self.assertEqual(state.update(102.0, 100.0, 102.0, 2.0), (-1, 1))

    def test_advance_emits_aligned_reversal_signals(self) -> None:
        config = DualTimeframeSupertrendTrackingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
        )
        strategy = DualTimeframeSupertrendTracking(config)
        self.assertEqual(strategy._advance(_bar(100.0, 101.0, 99.0, 1)), 0)
        self.assertEqual(strategy._advance(_bar(96.0, 98.0, 95.0, 2)), -1)
        self.assertEqual(strategy._advance(_bar(102.0, 103.0, 100.0, 3)), 1)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        instrument_id = InstrumentId.from_str(strategy_data.pop("instrument_id"))
        bar_type = BarType.from_str(strategy_data.pop("bar_type"))
        config = DualTimeframeSupertrendTrackingConfig(
            instrument_id=instrument_id,
            bar_type=bar_type,
            **strategy_data,
        )
        self.assertEqual(config.instrument_id, instrument_id)
        self.assertTrue(str(config.bar_type).startswith(str(config.instrument_id)))
        market = payload["backtest"]["markets"][0]
        self.assertEqual(market["instrument_id"], str(config.instrument_id))
        self.assertEqual(market["bar_type"], str(config.bar_type))


if __name__ == "__main__":
    unittest.main()

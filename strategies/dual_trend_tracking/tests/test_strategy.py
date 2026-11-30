import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_trend_tracking import DualTrendTracking, DualTrendTrackingConfig
from strategies.dual_trend_tracking.strategy import _DualTrendSignals


class DualTrendTrackingTests(unittest.TestCase):
    def test_source_defaults_construct_explicitly(self) -> None:
        config = DualTrendTrackingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            reversal_length=14,
            k_smoothing=1,
            d_length=3,
            level=50.0,
            oo_length=10,
            buy_band=0.92,
            sell_band=0.5,
            reverse=False,
        )
        strategy = DualTrendTracking(config)
        self.assertEqual(config.reversal_length, 14)
        self.assertEqual(config.k_smoothing, 1)
        self.assertEqual(config.d_length, 3)
        self.assertEqual(config.level, 50.0)
        self.assertEqual(config.oo_length, 10)
        self.assertEqual(config.buy_band, 0.92)
        self.assertEqual(config.sell_band, 0.5)
        self.assertFalse(config.reverse)
        self.assertIsInstance(strategy, DualTrendTracking)

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = preset["strategy"]
        config = DualTrendTrackingConfig(**strategy_values)
        self.assertEqual(str(config.instrument_id), preset["backtest"]["markets"][0]["instrument_id"])
        self.assertEqual(str(config.bar_type), preset["backtest"]["markets"][0]["bar_type"])
        self.assertGreaterEqual(config.warmup_days, 16)

    def test_components_must_agree_and_reverse_inverts_result(self) -> None:
        normal = _DualTrendSignals(
            reversal_length=2,
            k_smoothing=1,
            d_length=2,
            level=50.0,
            oo_length=1,
            buy_band=0.8,
            sell_band=0.2,
            reverse=False,
        )
        inverted = _DualTrendSignals(
            reversal_length=2,
            k_smoothing=1,
            d_length=2,
            level=50.0,
            oo_length=1,
            buy_band=0.8,
            sell_band=0.2,
            reverse=True,
        )
        bars = [
            (10.0, 0.0, 5.0),
            (10.0, 0.0, 9.5),
            (20.0, 0.0, 11.0),
        ]
        normal_results = [normal.update(*bar) for bar in bars]
        inverted_results = [inverted.update(*bar) for bar in bars]
        self.assertEqual(normal_results[-1], 1)
        self.assertEqual(inverted_results[-1], -1)

    def test_disagreement_returns_flat_signal(self) -> None:
        signals = _DualTrendSignals(
            reversal_length=2,
            k_smoothing=1,
            d_length=2,
            level=50.0,
            oo_length=1,
            buy_band=0.8,
            sell_band=0.2,
            reverse=False,
        )
        bars = [
            (10.0, 0.0, 5.0),
            (10.0, 0.0, 9.5),
            (20.0, 0.0, 11.0),
            (100.0, 0.0, 12.0),
        ]
        results = [signals.update(*bar) for bar in bars]
        self.assertEqual(results[-1], 0)


if __name__ == "__main__":
    unittest.main()

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dynamic_momentum_rsi import DynamicMomentumRsi, DynamicMomentumRsiConfig
from strategies.dynamic_momentum_rsi.strategy import (
    _DynamicMomentumRsiSignal,
    _map_correlation_to_length,
)


class DynamicMomentumRsiTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = DynamicMomentumRsiConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            momentum_length=10,
            min_rsi_length=20,
            max_rsi_length=50,
            overbought=70.0,
            oversold=30.0,
        )
        strategy = DynamicMomentumRsi(config)
        self.assertEqual(strategy._signal.rsi_length, 20)

    def test_correlation_mapping_matches_pine_rounding(self) -> None:
        self.assertEqual(_map_correlation_to_length(1.0, 20, 50), 20)
        self.assertEqual(_map_correlation_to_length(0.0, 20, 50), 35)
        self.assertEqual(_map_correlation_to_length(-1.0, 20, 50), 50)
        self.assertEqual(_map_correlation_to_length(None, 20, 50), 20)

    def test_signal_engine_initializes_and_stays_in_range(self) -> None:
        signal = _DynamicMomentumRsiSignal(4, 3, 7, 70.0, 30.0)
        result = None
        for close in [100, 102, 101, 104, 102, 106, 103, 108, 104, 109, 103, 110]:
            result = signal.update(float(close))
            self.assertGreaterEqual(signal.rsi_length, 3)
            self.assertLessEqual(signal.rsi_length, 7)
        self.assertIsNotNone(result)
        self.assertIsNotNone(signal.rsi)
        self.assertEqual(len(signal._pairs), 4)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        strategy_payload = payload["strategy"]
        config = DynamicMomentumRsiConfig(
            instrument_id=InstrumentId.from_str(strategy_payload["instrument_id"]),
            bar_type=BarType.from_str(strategy_payload["bar_type"]),
            momentum_length=strategy_payload["momentum_length"],
            min_rsi_length=strategy_payload["min_rsi_length"],
            max_rsi_length=strategy_payload["max_rsi_length"],
            overbought=strategy_payload["overbought"],
            oversold=strategy_payload["oversold"],
            warmup_days=strategy_payload["warmup_days"],
        )
        self.assertTrue(str(config.bar_type).startswith(f"{config.instrument_id}-"))
        self.assertLessEqual(config.min_rsi_length, config.max_rsi_length)
        self.assertLess(config.oversold, config.overbought)


if __name__ == "__main__":
    unittest.main()

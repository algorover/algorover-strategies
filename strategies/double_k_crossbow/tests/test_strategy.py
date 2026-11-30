import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.double_k_crossbow import DoubleKCrossbow, DoubleKCrossbowConfig
from strategies.double_k_crossbow.strategy import _Reversal123, _SpecialK


class PackageTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = DoubleKCrossbowConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            reversal_length=14,
            k_smoothing=1,
            d_length=3,
            reversal_level=50.0,
            special_k_smooth=10,
            reverse=False,
        )
        strategy = DoubleKCrossbow(config)
        self.assertEqual(strategy.config.reversal_length, 14)
        self.assertFalse(strategy.config.reverse)

    def test_reversal_signal_persists_without_a_new_trigger(self) -> None:
        signal = _Reversal123(length=2, k_smoothing=1, d_length=2, level=40.0)
        bars = [
            (10.0, 0.0, 4.0),
            (10.0, 0.0, 5.0),
            (10.0, 0.0, 6.0),
            (20.0, 0.0, 9.0),
        ]
        positions = [signal.update(high, low, close) for high, low, close in bars]
        self.assertEqual(positions[-1], 1)
        self.assertEqual(signal.update(10.0, 0.0, 9.5), 1)

    def test_special_k_warms_up_after_longest_component(self) -> None:
        signal = _SpecialK(smooth=10)
        for index in range(733):
            signal.update(100.0 + index * 0.1 + (index % 7) * 0.01)
        self.assertFalse(signal.initialized)
        signal.update(174.0)
        self.assertTrue(signal.initialized)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_payload = payload["strategy"]
        instrument_id = InstrumentId.from_str(strategy_payload.pop("instrument_id"))
        bar_type = BarType.from_str(strategy_payload.pop("bar_type"))
        config = DoubleKCrossbowConfig(
            instrument_id=instrument_id,
            bar_type=bar_type,
            **strategy_payload,
        )
        self.assertEqual(config.instrument_id, bar_type.instrument_id)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])


if __name__ == "__main__":
    unittest.main()

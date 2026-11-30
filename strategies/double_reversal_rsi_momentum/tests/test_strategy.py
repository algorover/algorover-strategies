import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy as _resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.double_reversal_rsi_momentum import (
    DoubleReversalRsiMomentum,
    DoubleReversalRsiMomentumConfig,
)
from strategies.double_reversal_rsi_momentum.strategy import _DoubleReversalSignal



def resolve_strategy(name: str):
    return _resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])

class PackageTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = DoubleReversalRsiMomentumConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
            length=14,
            k_smoothing=1,
            d_length=3,
            level=50.0,
            rsi_length=20,
            roc_length=20,
            buy_zone=30.0,
            sell_zone=70.0,
            reverse=False,
        )
        self.assertEqual(config.length, 14)
        self.assertEqual(config.k_smoothing, 1)
        self.assertEqual(config.rsi_length, 20)
        self.assertEqual(config.roc_length, 20)
        self.assertFalse(config.reverse)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = payload["strategy"]
        config = DoubleReversalRsiMomentumConfig(
            **{
                **values,
                "instrument_id": InstrumentId.from_str(values["instrument_id"]),
                "bar_type": BarType.from_str(values["bar_type"]),
            },
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertLess(config.buy_zone, config.sell_zone)
        self.assertGreaterEqual(config.warmup_days * 12, config.roc_length + config.rsi_length + 1)

    def test_combination_preserves_state_and_reverse_direction(self) -> None:
        signal = _DoubleReversalSignal(
            length=2,
            k_smoothing=1,
            d_length=1,
            level=50.0,
            rsi_length=1,
            roc_length=1,
            buy_zone=30.0,
            sell_zone=70.0,
            reverse=False,
        )
        signal.reversal_position = 1
        signal.rsi_position = 1
        signal._rsi.initialized = True
        signal._slow.update(50.0)
        self.assertEqual(signal.update(high=11.0, low=9.0, close=10.0), 1)
        signal.rsi_position = -1
        self.assertEqual(signal.update(high=11.0, low=9.0, close=10.0), 0)

        reversed_signal = _DoubleReversalSignal(
            length=2,
            k_smoothing=1,
            d_length=1,
            level=50.0,
            rsi_length=1,
            roc_length=1,
            buy_zone=30.0,
            sell_zone=70.0,
            reverse=True,
        )
        reversed_signal.reversal_position = 1
        reversed_signal.rsi_position = 1
        reversed_signal._rsi.initialized = True
        reversed_signal._slow.update(50.0)
        self.assertEqual(reversed_signal.update(high=11.0, low=9.0, close=10.0), -1)

    def test_discovery_resolves_exact_package_classes(self) -> None:
        descriptor = resolve_strategy("double_reversal_rsi_momentum")
        self.assertIs(descriptor.strategy_cls, DoubleReversalRsiMomentum)
        self.assertIs(descriptor.config_cls, DoubleReversalRsiMomentumConfig)


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy as _resolve_strategy
from strategies.double_reversal_percentage_change_bar import __all__
from strategies.double_reversal_percentage_change_bar.strategy import (
    DoubleReversalPercentageChangeBar,
)
from strategies.double_reversal_percentage_change_bar.strategy import (
    DoubleReversalPercentageChangeBarConfig,
)
from strategies.double_reversal_percentage_change_bar.strategy import DoubleReversalSignalState


PACKAGE_ROOT = Path(__file__).resolve().parents[1]



def resolve_strategy(name: str):
    return _resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])

def make_state(**overrides: object) -> DoubleReversalSignalState:
    """Build a compact state for deterministic signal tests."""
    values: dict[str, object] = {
        "length": 3,
        "k_smoothing": 1,
        "d_length": 2,
        "level": 50.0,
        "use_price_change": False,
        "lookback": 1,
        "sell_zone": -0.01,
        "buy_zone": 0.01,
        "reverse": False,
    }
    values.update(overrides)
    return DoubleReversalSignalState(**values)  # type: ignore[arg-type]


class DoubleReversalSignalStateTest(unittest.TestCase):
    def test_agreeing_reversal_and_percentage_signals_go_long(self) -> None:
        state = make_state()
        bars = [
            (10.0, 1.0, 8.0),
            (10.0, 1.0, 9.0),
            (10.0, 1.0, 10.0),
            (11.0, 1.0, 11.0),
            (20.0, 1.0, 12.0),
        ]
        targets = [state.update(high=high, low=low, close=close) for high, low, close in bars]
        self.assertEqual(targets[-1], 1)

    def test_agreeing_reversal_and_percentage_signals_go_short(self) -> None:
        state = make_state()
        bars = [
            (20.0, 1.0, 12.0),
            (100.0, 1.0, 11.0),
            (20.0, 1.0, 10.0),
            (20.0, 1.0, 9.0),
            (20.0, 1.0, 8.0),
        ]
        targets = [state.update(high=high, low=low, close=close) for high, low, close in bars]
        self.assertEqual(targets[-1], -1)

    def test_disagreement_flattens_without_erasing_component_state(self) -> None:
        state = make_state()
        bars = [
            (10.0, 1.0, 8.0),
            (10.0, 1.0, 9.0),
            (10.0, 1.0, 10.0),
            (11.0, 1.0, 11.0),
            (20.0, 1.0, 12.0),
        ]
        for high, low, close in bars:
            state.update(high=high, low=low, close=close)
        self.assertEqual(state.update(high=20.0, low=1.0, close=10.0), 0)
        self.assertEqual(state.reversal_position, 1)
        self.assertEqual(state.change_position, -1)

    def test_reverse_flips_only_the_combined_target(self) -> None:
        state = make_state(reverse=True)
        bars = [
            (10.0, 1.0, 8.0),
            (10.0, 1.0, 9.0),
            (10.0, 1.0, 10.0),
            (11.0, 1.0, 11.0),
            (20.0, 1.0, 12.0),
        ]
        target = 0
        for high, low, close in bars:
            target = state.update(high=high, low=low, close=close)
        self.assertEqual(target, -1)
        self.assertEqual(state.reversal_position, 1)
        self.assertEqual(state.change_position, 1)

    def test_explicit_config_preserves_fmz_source_defaults(self) -> None:
        config = DoubleReversalPercentageChangeBarConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            length=14,
            k_smoothing=1,
            d_length=3,
            level=50.0,
            use_price_change=False,
            lookback=1,
            sell_zone=-0.33,
            buy_zone=0.33,
            reverse=False,
        )
        self.assertEqual(config.length, 14)
        self.assertEqual(config.k_smoothing, 1)
        self.assertEqual(config.d_length, 3)
        self.assertEqual(config.level, 50.0)
        self.assertFalse(config.use_price_change)
        self.assertEqual(config.lookback, 1)
        self.assertEqual(config.sell_zone, -0.33)
        self.assertEqual(config.buy_zone, 0.33)
        self.assertFalse(config.reverse)


class PackageContractTest(unittest.TestCase):
    def test_package_exports_exactly_one_config_and_strategy(self) -> None:
        self.assertEqual(
            __all__,
            [
                "DoubleReversalPercentageChangeBar",
                "DoubleReversalPercentageChangeBarConfig",
            ],
        )
        self.assertTrue(issubclass(DoubleReversalPercentageChangeBarConfig, StrategyConfig))
        self.assertTrue(issubclass(DoubleReversalPercentageChangeBar, Strategy))

    def test_default_preset_is_loadable_and_internally_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())
        strategy = payload["strategy"]
        market = payload["backtest"]["markets"][0]
        config = DoubleReversalPercentageChangeBarConfig(
            **{
                **strategy,
                "instrument_id": InstrumentId.from_str(strategy["instrument_id"]),
                "bar_type": BarType.from_str(strategy["bar_type"]),
            }
        )
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(payload["backtest"]["days"], 90)
        self.assertFalse(payload["backtest"]["download"])

    def test_local_discovery_resolves_strategy(self) -> None:
        descriptor = resolve_strategy("double_reversal_percentage_change_bar")
        self.assertIs(descriptor.strategy_cls, DoubleReversalPercentageChangeBar)
        self.assertIs(descriptor.config_cls, DoubleReversalPercentageChangeBarConfig)


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import inspect
import json
from pathlib import Path
import unittest

from algorover_backtest_core.discovery import instantiate_config_class
from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.crypto_big_move_stochastic_rsi as package
from strategies.crypto_big_move_stochastic_rsi.strategy import CryptoBigMoveStochasticRsiStrategy
from strategies.crypto_big_move_stochastic_rsi.strategy import CryptoBigMoveStochasticRsiStrategyConfig
from strategies.crypto_big_move_stochastic_rsi.strategy import _PineRsi
from strategies.crypto_big_move_stochastic_rsi.strategy import _StochasticRsi


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class CryptoBigMoveStochasticRsiStrategyTest(unittest.TestCase):
    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        configs = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.crypto_big_move_stochastic_rsi")
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        strategies = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.crypto_big_move_stochastic_rsi")
            and issubclass(value, Strategy)
            and value is not Strategy
        ]

        self.assertEqual(configs, [CryptoBigMoveStochasticRsiStrategyConfig])
        self.assertEqual(strategies, [CryptoBigMoveStochasticRsiStrategy])

    def test_discovery_resolves_the_package(self) -> None:
        descriptor = resolve_strategy("crypto_big_move_stochastic_rsi", strategies_root=Path(__file__).resolve().parents[2])

        self.assertIs(descriptor.strategy_cls, CryptoBigMoveStochasticRsiStrategy)
        self.assertIs(descriptor.config_cls, CryptoBigMoveStochasticRsiStrategyConfig)

    def test_source_defaults_are_explicitly_constructible(self) -> None:
        config = CryptoBigMoveStochasticRsiStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            lookback_period=24,
            big_move_threshold_pct=2.5,
            rsi_length=14,
            stochastic_length=14,
            k_smoothing=3,
            d_smoothing=3,
            order_fraction=0.1,
        )

        self.assertEqual(config.lookback_period, 24)
        self.assertEqual(config.big_move_threshold_pct, 2.5)
        self.assertEqual(config.rsi_length, 14)
        self.assertEqual(config.stochastic_length, 14)
        self.assertEqual(config.k_smoothing, 3)
        self.assertEqual(config.d_smoothing, 3)
        self.assertEqual(config.order_fraction, 0.1)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        config = instantiate_config_class(CryptoBigMoveStochasticRsiStrategyConfig, payload["strategy"])

        self.assertLess(config.oversold_threshold, config.overbought_threshold)
        self.assertGreaterEqual(config.warmup_days * 24, 32)
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], str(config.bar_type))

    def test_signal_preserves_move_and_extreme_thresholds(self) -> None:
        signal = CryptoBigMoveStochasticRsiStrategy._signal_direction
        common = {
            "big_move_threshold_pct": 2.5,
            "oversold_threshold": 3.0,
            "overbought_threshold": 97.0,
        }

        self.assertEqual(signal(percent_change=0.025, current_k=2.9, current_d=50.0, **common), 1)
        self.assertEqual(signal(percent_change=0.03, current_k=50.0, current_d=97.1, **common), -1)
        self.assertEqual(signal(percent_change=0.0249, current_k=2.0, current_d=2.0, **common), 0)
        self.assertEqual(signal(percent_change=0.03, current_k=3.0, current_d=97.0, **common), 0)

    def test_rsi_uses_wilder_seed_and_update(self) -> None:
        rsi = _PineRsi(3)

        self.assertIsNone(rsi.update(1.0))
        self.assertIsNone(rsi.update(2.0))
        self.assertIsNone(rsi.update(3.0))
        self.assertAlmostEqual(rsi.update(2.0), 200.0 / 3.0)
        self.assertAlmostEqual(rsi.update(3.0), 700.0 / 9.0)

    def test_stochastic_rsi_returns_smoothed_k_and_d(self) -> None:
        indicator = _StochasticRsi(stochastic_length=3, k_smoothing=2, d_smoothing=2)

        self.assertEqual(indicator.update(10.0), (None, None))
        self.assertEqual(indicator.update(20.0), (None, None))
        self.assertEqual(indicator.update(30.0), (None, None))
        self.assertEqual(indicator.update(20.0), (50.0, None))
        current_k, current_d = indicator.update(10.0)
        self.assertAlmostEqual(current_k or 0.0, 0.0)
        self.assertAlmostEqual(current_d or 0.0, 25.0)

    def test_python_sources_are_ascii_only(self) -> None:
        for source in PACKAGE_ROOT.rglob("*.py"):
            text = source.read_text(encoding="utf-8")
            self.assertTrue(text.isascii(), source)


if __name__ == "__main__":
    unittest.main()

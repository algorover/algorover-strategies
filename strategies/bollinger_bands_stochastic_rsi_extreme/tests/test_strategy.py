from __future__ import annotations

import inspect
import json
from pathlib import Path
import unittest

from algorover_backtest_core.discovery import instantiate_config_class
from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

import strategies.bollinger_bands_stochastic_rsi_extreme as package
from strategies.bollinger_bands_stochastic_rsi_extreme.strategy import _PineStochasticRsi
from strategies.bollinger_bands_stochastic_rsi_extreme.strategy import BollingerBandsStochasticRsiExtremeStrategy
from strategies.bollinger_bands_stochastic_rsi_extreme.strategy import BollingerBandsStochasticRsiExtremeStrategyConfig


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class BollingerBandsStochasticRsiExtremeStrategyTest(unittest.TestCase):
    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        configs = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.bollinger_bands_stochastic_rsi_extreme")
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        strategies = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.bollinger_bands_stochastic_rsi_extreme")
            and issubclass(value, Strategy)
            and value is not Strategy
        ]

        self.assertEqual(configs, [BollingerBandsStochasticRsiExtremeStrategyConfig])
        self.assertEqual(strategies, [BollingerBandsStochasticRsiExtremeStrategy])

    def test_discovery_resolves_the_package(self) -> None:
        descriptor = resolve_strategy("bollinger_bands_stochastic_rsi_extreme", strategies_root=Path(__file__).parents[2])

        self.assertIs(descriptor.strategy_cls, BollingerBandsStochasticRsiExtremeStrategy)
        self.assertIs(descriptor.config_cls, BollingerBandsStochasticRsiExtremeStrategyConfig)

    def test_default_config_preserves_source_inputs_and_bar_spec(self) -> None:
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
        config = instantiate_config_class(BollingerBandsStochasticRsiExtremeStrategyConfig, payload["strategy"])

        self.assertEqual(config.bollinger_length, 7)
        self.assertEqual(config.bollinger_multiplier, 2.0)
        self.assertEqual(config.smooth_k, 3)
        self.assertEqual(config.smooth_d, 3)
        self.assertEqual(config.rsi_length, 14)
        self.assertEqual(config.stochastic_length, 14)
        self.assertEqual(config.upper_limit, 90.0)
        self.assertEqual(config.lower_limit, 10.0)
        self.assertEqual(config.warmup_days, 1)
        self.assertTrue(str(config.bar_type).endswith("15-MINUTE-LAST-EXTERNAL"))

    def test_signal_preserves_inverted_source_entries_and_strict_comparisons(self) -> None:
        signal = BollingerBandsStochasticRsiExtremeStrategy._signal_direction
        common = {"upper_limit": 90.0, "lower_limit": 10.0}

        self.assertEqual(signal(previous_close=111, close=109, previous_upper=110, upper=110,
                                previous_lower=90, lower=90, previous_k=91, previous_d=92, **common), 1)
        self.assertEqual(signal(previous_close=89, close=91, previous_upper=110, upper=110,
                                previous_lower=90, lower=90, previous_k=9, previous_d=8, **common), -1)
        self.assertEqual(signal(previous_close=110, close=109, previous_upper=110, upper=110,
                                previous_lower=90, lower=90, previous_k=91, previous_d=92, **common), 0)
        self.assertEqual(signal(previous_close=111, close=110, previous_upper=110, upper=110,
                                previous_lower=90, lower=90, previous_k=91, previous_d=92, **common), 0)
        self.assertEqual(signal(previous_close=111, close=109, previous_upper=110, upper=110,
                                previous_lower=90, lower=90, previous_k=90, previous_d=92, **common), 0)

    def test_stochastic_rsi_warms_up_and_stays_bounded(self) -> None:
        indicator = _PineStochasticRsi(14, 14, 3, 3)
        values = [100.0 + ((index % 9) - 4) * 0.7 + index * 0.05 for index in range(40)]
        outputs = [indicator.update(value) for value in values]

        self.assertTrue(all(output is None for output in outputs[:31]))
        ready = [output for output in outputs if output is not None]
        self.assertGreater(len(ready), 0)
        for k, d in ready:
            self.assertGreaterEqual(k, 0.0)
            self.assertLessEqual(k, 100.0)
            self.assertGreaterEqual(d, 0.0)
            self.assertLessEqual(d, 100.0)

    def test_managed_sizing_and_safe_exit_topology(self) -> None:
        source = inspect.getsource(BollingerBandsStochasticRsiExtremeStrategy)
        self.assertIn("sizing_snapshot(self, price)", source)
        self.assertIn("current_gross_exposure", source)
        self.assertIn("reserved_open_order_exposure", source)
        self.assertIn("max_equivalent_leverage", source)
        self.assertIn("_pending_direction", source)
        self.assertIn("reduce_only=True", source)
        self.assertIn("stop_loss_pct", source)
        self.assertIn("max_hold_bars", source)

    def test_python_sources_are_ascii_only(self) -> None:
        for source in PACKAGE_ROOT.rglob("*.py"):
            text = source.read_text(encoding="utf-8")
            self.assertTrue(text.isascii(), source)


if __name__ == "__main__":
    unittest.main()

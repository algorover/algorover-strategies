import inspect
import unittest

from nautilus_trader.config import StrategyConfig
from nautilus_trader.trading.strategy import Strategy

import strategies.bollinger_bands_rsi_obv as package
from strategies.bollinger_bands_rsi_obv.strategy import BollingerBandsRsiObvStrategy
from strategies.bollinger_bands_rsi_obv.strategy import BollingerBandsRsiObvStrategyConfig


class BollingerBandsRsiObvPackageTest(unittest.TestCase):
    def test_package_exposes_exactly_one_config_and_strategy(self) -> None:
        concrete_configs = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.bollinger_bands_rsi_obv")
            and issubclass(value, StrategyConfig)
            and value is not StrategyConfig
        ]
        concrete_strategies = [
            value
            for value in vars(package).values()
            if inspect.isclass(value)
            and value.__module__.startswith("strategies.bollinger_bands_rsi_obv")
            and issubclass(value, Strategy)
            and value is not Strategy
        ]

        self.assertEqual(concrete_configs, [BollingerBandsRsiObvStrategyConfig])
        self.assertEqual(concrete_strategies, [BollingerBandsRsiObvStrategy])
        self.assertEqual(
            package.__all__,
            ["BollingerBandsRsiObvStrategy", "BollingerBandsRsiObvStrategyConfig"],
        )

    def test_entry_conditions_preserve_signal_direction(self) -> None:
        target = BollingerBandsRsiObvStrategy._target_direction

        self.assertEqual(
            target(
                current_direction=0,
                close=101.0,
                basis=100.0,
                upper=110.0,
                lower=90.0,
                rsi=50.1,
                obv_change=12.0,
            ),
            1,
        )
        self.assertEqual(
            target(
                current_direction=0,
                close=99.0,
                basis=100.0,
                upper=110.0,
                lower=90.0,
                rsi=49.9,
                obv_change=-12.0,
            ),
            -1,
        )

    def test_strict_thresholds_do_not_create_signals(self) -> None:
        target = BollingerBandsRsiObvStrategy._target_direction

        self.assertEqual(
            target(
                current_direction=0,
                close=101.0,
                basis=100.0,
                upper=110.0,
                lower=90.0,
                rsi=50.0,
                obv_change=12.0,
            ),
            0,
        )
        self.assertEqual(
            target(
                current_direction=0,
                close=99.0,
                basis=100.0,
                upper=110.0,
                lower=90.0,
                rsi=49.0,
                obv_change=0.0,
            ),
            0,
        )

    def test_outer_bands_exit_matching_positions(self) -> None:
        target = BollingerBandsRsiObvStrategy._target_direction
        neutral_signal = {"basis": 100.0, "rsi": 50.0, "obv_change": 0.0}

        self.assertEqual(
            target(
                current_direction=1,
                close=89.0,
                upper=110.0,
                lower=90.0,
                **neutral_signal,
            ),
            0,
        )
        self.assertEqual(
            target(
                current_direction=-1,
                close=111.0,
                upper=110.0,
                lower=90.0,
                **neutral_signal,
            ),
            0,
        )

    def test_opposing_entry_reverses_before_outer_band_exit(self) -> None:
        self.assertEqual(
            BollingerBandsRsiObvStrategy._target_direction(
                current_direction=1,
                close=99.0,
                basis=100.0,
                upper=110.0,
                lower=90.0,
                rsi=49.0,
                obv_change=-1.0,
            ),
            -1,
        )

    def test_rsi_value_handles_pine_boundaries(self) -> None:
        value = BollingerBandsRsiObvStrategy._rsi_value

        self.assertEqual(value(1.0, 0.0), 100.0)
        self.assertEqual(value(0.0, 1.0), 0.0)
        self.assertEqual(value(1.0, 1.0), 50.0)
        self.assertIsNone(value(0.0, 0.0))

    def test_managed_sizing_and_safe_exit_topology(self) -> None:
        source = inspect.getsource(BollingerBandsRsiObvStrategy)
        self.assertIn("sizing_snapshot(self, close)", source)
        self.assertIn("current_gross_exposure", source)
        self.assertIn("reserved_open_order_exposure", source)
        self.assertIn("max_equivalent_leverage", source)
        self.assertIn("_pending_direction", source)
        self.assertIn("reduce_only=True", source)
        self.assertIn("stop_loss_pct", source)
        self.assertIn("max_hold_bars", source)


if __name__ == "__main__":
    unittest.main()

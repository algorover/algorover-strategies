import json
import unittest
from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.bilinear_regression_trend_following import (
    BilinearRegressionTrendFollowing,
    BilinearRegressionTrendFollowingConfig,
)
from strategies.bilinear_regression_trend_following.strategy import (
    _LinearRegression,
    _cross_signals,
)


PACKAGE_DIR = Path(__file__).resolve().parents[1]


def _bar(bar_type: BarType, close: float, ts: int) -> Bar:
    price = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=bar_type,
        open=price,
        high=price,
        low=price,
        close=price,
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str(
            "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
        )

    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = BilinearRegressionTrendFollowingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            fast_length=13,
            slow_length=55,
            fast_offset=0,
            slow_offset=0,
            threshold=0.0,
            ema_length=200,
            initial_capital=100000.0,
            leverage=1.0,
            order_fraction=1.0,
        )
        self.assertEqual(config.fast_length, 13)
        self.assertEqual(config.slow_length, 55)
        self.assertEqual(config.threshold, 0.0)

    def test_linear_regression_matches_line_endpoint_and_offset(self) -> None:
        endpoint = _LinearRegression(length=3, offset=0)
        offset = _LinearRegression(length=3, offset=1)
        for value in (1.0, 3.0, 5.0):
            endpoint_value = endpoint.update(value)
            offset_value = offset.update(value)
        self.assertAlmostEqual(endpoint_value, 5.0)
        self.assertAlmostEqual(offset_value, 3.0)

    def test_cross_signals_match_pine_boundary_semantics(self) -> None:
        self.assertEqual(_cross_signals(0.0, 0.1, 0.0), (True, False))
        self.assertEqual(_cross_signals(0.0, -0.1, 0.0), (False, True))
        self.assertEqual(_cross_signals(None, 0.1, 0.0), (False, False))

    def test_strategy_enters_only_when_cross_is_above_ema(self) -> None:
        config = BilinearRegressionTrendFollowingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            fast_length=2,
            slow_length=3,
            ema_length=3,
            initial_capital=100000.0,
            leverage=1.0,
            order_fraction=1.0,
        )
        strategy = BilinearRegressionTrendFollowing(config)
        results = [
            strategy._advance(_bar(self.bar_type, close, index))
            for index, close in enumerate((3.0, 2.0, 1.0, 2.0))
        ]
        self.assertEqual(results[-1], (True, False))

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        preset = json.loads(
            (PACKAGE_DIR / "configs" / "default.json").read_text(encoding="utf-8"),
        )
        strategy_config = preset["strategy"]
        config = BilinearRegressionTrendFollowingConfig(
            instrument_id=InstrumentId.from_str(strategy_config["instrument_id"]),
            bar_type=BarType.from_str(strategy_config["bar_type"]),
            fast_length=strategy_config["fast_length"],
            slow_length=strategy_config["slow_length"],
            fast_offset=strategy_config["fast_offset"],
            slow_offset=strategy_config["slow_offset"],
            threshold=strategy_config["threshold"],
            ema_length=strategy_config["ema_length"],
            warmup_days=strategy_config["warmup_days"],
            initial_capital=strategy_config["initial_capital"],
            leverage=strategy_config["leverage"],
            order_fraction=strategy_config["order_fraction"],
            max_total_exposure_fraction=strategy_config["max_total_exposure_fraction"],
            max_equivalent_leverage=strategy_config["max_equivalent_leverage"],
        )
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertEqual(config.warmup_days, 200)  # Preserve the configured preload; indicators may become ready later.
        self.assertFalse(preset["backtest"]["download"])

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "bilinear_regression_trend_following",
            strategies_root=Path(__file__).parents[2],
        )
        self.assertIs(descriptor.strategy_cls, BilinearRegressionTrendFollowing)
        self.assertIs(descriptor.config_cls, BilinearRegressionTrendFollowingConfig)

    def _managed_strategy(self):
        strategy = BilinearRegressionTrendFollowing(BilinearRegressionTrendFollowingConfig(
            instrument_id=InstrumentId.from_str("HYPEUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("HYPEUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100.0,
            leverage=1.0,
            order_fraction=1.0,
            max_total_exposure_fraction=1.0,
            max_equivalent_leverage=1.0,
        ))
        strategy.instrument = SimpleNamespace(
            multiplier=2.0,
            min_quantity=None,
            min_notional=None,
            make_qty=lambda raw, round_down: Quantity.from_str(f"{raw:.3f}"),
        )
        return strategy

    def test_managed_sizing_caps_full_equity_target(self):
        strategy = self._managed_strategy()
        output = StringIO()
        with patch(
            "strategies.bilinear_regression_trend_following.strategy.sizing_snapshot",
            return_value=(100.0, 0.0, 0.0),
        ), redirect_stdout(output):
            quantity = strategy._quantity(10.0)
        self.assertEqual(quantity.as_double(), 5.0)
        for gross, reserved in ((100.0, 0.0), (0.0, 100.0)):
            output = StringIO()
            with patch(
                "strategies.bilinear_regression_trend_following.strategy.sizing_snapshot",
                return_value=(100.0, gross, reserved),
            ), redirect_stdout(output):
                self.assertIsNone(strategy._quantity(10.0))
            self.assertIn('"event":"order_sizing.rejected"', output.getvalue())


if __name__ == "__main__":
    unittest.main()

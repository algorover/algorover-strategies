import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.delta_rsi_polynomial_trend import (
    DeltaRsiPolynomialTrendConfig,
    DeltaRsiPolynomialTrendStrategy,
)
from strategies.delta_rsi_polynomial_trend.strategy import (
    _polynomial_derivative,
    _signal_flags,
)


class DeltaRsiPolynomialTrendTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = DeltaRsiPolynomialTrendConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL",
            ),
            polynomial_order=2,
            rsi_length=21,
            regression_length=21,
            signal_length=9,
            buy_condition="Zero-Crossing",
            sell_condition="Zero-Crossing",
            exit_condition="Zero-Crossing",
            enable_long=True,
            enable_short=True,
            use_rmse_filter=False,
            rmse_threshold_pct=10.0,
            order_fraction=0.1,
            warmup_days=9,
        )
        strategy = DeltaRsiPolynomialTrendStrategy(config)
        self.assertEqual(strategy.config.polynomial_order, 2)
        self.assertFalse(strategy.config.use_rmse_filter)

    def test_polynomial_derivative_matches_newest_point(self):
        linear, linear_error = _polynomial_derivative([3.0, 5.0, 7.0, 9.0], 1)
        quadratic, quadratic_error = _polynomial_derivative(
            [1.0, 4.0, 9.0, 16.0],
            2,
        )
        self.assertAlmostEqual(linear, 2.0)
        self.assertAlmostEqual(linear_error, 0.0)
        self.assertAlmostEqual(quadratic, 8.0)
        self.assertAlmostEqual(quadratic_error, 0.0)

    def test_source_signal_directions_are_preserved(self):
        self.assertEqual(
            _signal_flags("Zero-Crossing", 0.2, -0.1, -0.3, 0.0, 0.0),
            (True, False),
        )
        self.assertEqual(
            _signal_flags("Direction Change", -0.2, -0.5, -0.3, 0.0, 0.0),
            (True, False),
        )
        self.assertEqual(
            _signal_flags("Signal Line Crossing", -0.1, 0.2, 0.3, 0.0, 0.1),
            (False, True),
        )

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = DeltaRsiPolynomialTrendConfig(
            **{
                **strategy_data,
                "instrument_id": InstrumentId.from_str(strategy_data["instrument_id"]),
                "bar_type": BarType.from_str(strategy_data["bar_type"]),
            },
        )
        DeltaRsiPolynomialTrendStrategy(config)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertFalse(payload["backtest"]["download"])

    def test_polynomial_order_must_fit_inside_window(self):
        with self.assertRaisesRegex(ValueError, "polynomial_order"):
            DeltaRsiPolynomialTrendStrategy(
                DeltaRsiPolynomialTrendConfig(
                    instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                    bar_type=BarType.from_str(
                        "BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL",
                    ),
                    polynomial_order=3,
                    regression_length=3,
                ),
            )


if __name__ == "__main__":
    unittest.main()

from types import SimpleNamespace
from unittest.mock import Mock
import pytest


def test_holding_exit_precedes_unready_oscillator_and_pending():
    strategy=SimpleNamespace(config=SimpleNamespace(instrument_id='id',bar_type='bar',max_hold_bars=42),
        instrument=object(),_advance=lambda _:None,_held_bars=41,
        portfolio=SimpleNamespace(is_flat=lambda _:False),cancel_all_orders=Mock(),close_all_positions=Mock(),
        _has_pending=lambda:True,_submit_entry=Mock())
    strategy._holding_limit_reached=lambda:DeltaRsiPolynomialTrendStrategy._holding_limit_reached(strategy)
    DeltaRsiPolynomialTrendStrategy.on_bar(strategy,SimpleNamespace(bar_type='bar'))
    strategy.cancel_all_orders.assert_called_once_with('id')
    strategy.close_all_positions.assert_called_once_with('id',reduce_only=True)
    strategy._submit_entry.assert_not_called()


def test_normalized_rsi_preserves_polynomial_signal_scale_and_rmse():
    samples=[.3,.35,.31,.42,.51,.48]
    derivative,error=_polynomial_derivative(samples,2)
    scaled,scaled_error=_polynomial_derivative([100*v for v in samples],2)
    assert scaled==pytest.approx(100*derivative)
    assert scaled_error==pytest.approx(error)

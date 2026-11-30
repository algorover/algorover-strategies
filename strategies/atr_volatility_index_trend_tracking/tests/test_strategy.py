import json
import unittest
from pathlib import Path
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

import strategies.atr_volatility_index_trend_tracking as package
from strategies.atr_volatility_index_trend_tracking import AtrVolatilityIndexTrendTracking
from strategies.atr_volatility_index_trend_tracking import AtrVolatilityIndexTrendTrackingConfig
from strategies.atr_volatility_index_trend_tracking.strategy import calculate_choppiness
from strategies.atr_volatility_index_trend_tracking.strategy import evaluate_signal
from strategies.atr_volatility_index_trend_tracking.strategy import update_renko_direction


PACKAGE_ROOT = Path(__file__).resolve().parents[1]


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = AtrVolatilityIndexTrendTrackingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL",
            ),
            initial_capital=100000, order_fraction=0.1,
        )

        self.assertEqual(config.renko_atr_period, 14)
        self.assertEqual(config.chop_length, 14)
        self.assertEqual(config.ema_period, 8)
        self.assertEqual(config.allocation_percent, 10.0)
        self.assertEqual(config.take_profit_ticks, 20.0)
        self.assertEqual(config.stop_loss_ticks, 10.0)

    def test_choppiness_and_shared_upper_crossunder_signal(self):
        value = calculate_choppiness(
            true_ranges=[2.0, 2.0, 2.0, 2.0],
            highs=[10.0, 11.0, 12.0, 13.0],
            lows=[8.0, 9.0, 10.0, 11.0],
        )
        self.assertIsNotNone(value)
        self.assertAlmostEqual(value, 100.0 * 0.2041199826559248 / 0.6020599913279624)
        self.assertEqual(
            evaluate_signal(
                previous_choppiness=65.0,
                choppiness=60.0,
                close=101.0,
                ema=100.0,
                direction=1,
            ),
            (True, False),
        )
        self.assertEqual(
            evaluate_signal(
                previous_choppiness=65.0,
                choppiness=60.0,
                close=99.0,
                ema=100.0,
                direction=-1,
            ),
            (False, True),
        )

    def test_renko_anchor_requires_a_full_box_move(self):
        self.assertEqual(
            update_renko_direction(anchor=100.0, direction=1, close=104.0, box_size=5.0),
            (100.0, 1),
        )
        self.assertEqual(
            update_renko_direction(anchor=100.0, direction=1, close=94.0, box_size=5.0),
            (94.0, -1),
        )

    def test_recommended_preset_is_loadable_and_consistent(self):
        payload = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text())
        strategy_data = payload["strategy"]
        instrument_id = InstrumentId.from_str(strategy_data["instrument_id"])
        bar_type = BarType.from_str(strategy_data["bar_type"])
        config = AtrVolatilityIndexTrendTrackingConfig(
            instrument_id=instrument_id,
            bar_type=bar_type,
            renko_atr_period=strategy_data["renko_atr_period"],
            chop_length=strategy_data["chop_length"],
            ema_period=strategy_data["ema_period"],
            allocation_percent=strategy_data["allocation_percent"],
            initial_capital=strategy_data["initial_capital"],
            order_fraction=strategy_data["order_fraction"],
            take_profit_ticks=strategy_data["take_profit_ticks"],
            stop_loss_ticks=strategy_data["stop_loss_ticks"],
            warmup_days=strategy_data["warmup_days"],
        )

        self.assertIsInstance(
            AtrVolatilityIndexTrendTracking(config),
            AtrVolatilityIndexTrendTracking,
        )
        self.assertTrue(str(bar_type).startswith(f"{instrument_id}-"))
        self.assertGreaterEqual(config.warmup_days, max(config.renko_atr_period, config.chop_length))
        market = payload["backtest"]["markets"][0]
        self.assertEqual(market["instrument_id"], strategy_data["instrument_id"])
        self.assertEqual(market["bar_type"], strategy_data["bar_type"])
        self.assertFalse(payload["backtest"]["download"])

    def test_package_exports_exact_strategy_pair(self):
        self.assertEqual(
            package.__all__,
            [
                "AtrVolatilityIndexTrendTracking",
                "AtrVolatilityIndexTrendTrackingConfig",
            ],
        )
        self.assertTrue(issubclass(AtrVolatilityIndexTrendTrackingConfig, StrategyConfig))
        self.assertTrue(issubclass(AtrVolatilityIndexTrendTracking, Strategy))

    def test_marketplace_version_and_identity(self):
        manifest = json.loads((PACKAGE_ROOT / "marketplace.json").read_text())
        self.assertEqual(manifest["slug"], "atr-volatility-index-trend-tracking")
        self.assertEqual(manifest["taxonomy"]["directionality"], "long_short")

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = json.loads((PACKAGE_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))["strategy"]


def _sizing_kwargs() -> dict[str, float]:
    return {
        "initial_capital": float(DEFAULTS["initial_capital"]),
        "leverage": float(DEFAULTS["leverage"]),
        "order_fraction": float(DEFAULTS["order_fraction"]),
        "max_total_exposure_fraction": float(DEFAULTS["max_total_exposure_fraction"]),
        "max_equivalent_leverage": float(DEFAULTS["max_equivalent_leverage"]),
    }


class ExposureRejectTests(unittest.TestCase):
    def test_existing_exposure_rejects_additional_opening_notional(self) -> None:
        equity = float(DEFAULTS["initial_capital"])
        leverage = float(DEFAULTS["leverage"])
        order_fraction = float(DEFAULTS["order_fraction"])
        max_total_exposure_fraction = float(DEFAULTS["max_total_exposure_fraction"])
        max_equivalent_leverage = float(DEFAULTS["max_equivalent_leverage"])
        exposure_cap = equity * max_equivalent_leverage
        order_notional = equity * order_fraction * leverage
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                **_sizing_kwargs(),
                price=100.0,
                contract_multiplier=1.0,
                current_equity=equity,
                current_gross_exposure=exposure_cap - order_notional + 1.0,
                reserved_open_order_exposure=0.0,
            )

    def test_reserved_opening_exposure_rejects_second_entry(self) -> None:
        equity = float(DEFAULTS["initial_capital"])
        leverage = float(DEFAULTS["leverage"])
        order_fraction = float(DEFAULTS["order_fraction"])
        max_total_exposure_fraction = float(DEFAULTS["max_total_exposure_fraction"])
        max_equivalent_leverage = float(DEFAULTS["max_equivalent_leverage"])
        exposure_cap = equity * max_equivalent_leverage
        order_notional = equity * order_fraction * leverage
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                **_sizing_kwargs(),
                price=100.0,
                contract_multiplier=1.0,
                current_equity=equity,
                current_gross_exposure=0.0,
                reserved_open_order_exposure=exposure_cap - order_notional + 1.0,
            )


if __name__ == "__main__":
    unittest.main()

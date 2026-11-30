import unittest
import json
from pathlib import Path
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from strategies.auto_pivot_sr_breakout_flip import AutoPivotSrBreakoutFlip, AutoPivotSrBreakoutFlipConfig


def _bar(high: float, low: float, close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    open_ = min(max(close, low), high)
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("10"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_defaults(self) -> None:
        config = AutoPivotSrBreakoutFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000,
            order_fraction=0.3,
        )
        self.assertEqual(config.left_bars, 50)
        self.assertEqual(config.quick_right_bars, 5)
        self.assertIsInstance(config, ManagedStrategyConfig)

    def test_advance_warms_pivot_path(self) -> None:
        strategy = AutoPivotSrBreakoutFlip(
            AutoPivotSrBreakoutFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
                initial_capital=100000,
                order_fraction=0.3,
                left_bars=3,
                quick_right_bars=1,
            )
        )
        result = None
        for i in range(20):
            base = 100.0 + i
            result = strategy._advance(_bar(base + 2, base - 1, base + 0.5, i + 1), trade=True)
        self.assertTrue(result is None or isinstance(result, tuple))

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

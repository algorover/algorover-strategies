import unittest
import json
from pathlib import Path
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.atr_trendline_color_breakout_long import (
    AtrTrendlineColorBreakoutLong,
    AtrTrendlineColorBreakoutLongConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = AtrTrendlineColorBreakoutLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000, order_fraction=0.3,
        )
        strategy = AtrTrendlineColorBreakoutLong(config)
        self.assertEqual(strategy.config.atr_period, 120)

    def test_advance_synthetic_bars(self):
        config = AtrTrendlineColorBreakoutLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            initial_capital=100000, order_fraction=0.3,
            atr_period=5,
            warmup_days=30,
        )
        strategy = AtrTrendlineColorBreakoutLong(config)
        bar_type = config.bar_type
        for i, close in enumerate(range(100, 130), start=1):
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(str(close - 1)),
                high=Price.from_str(str(close + 3)),
                low=Price.from_str(str(close - 3)),
                close=Price.from_str(str(close)),
                volume=Quantity.from_str("1"),
                ts_event=i,
                ts_init=i,
            )
            strategy._advance(bar, trade=False)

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

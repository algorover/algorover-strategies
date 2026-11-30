import unittest
import json
from pathlib import Path
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from strategies.autofib_golden_pocket_band_bracket import (
    AutofibGoldenPocketBandBracket,
    AutofibGoldenPocketBandBracketConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = AutofibGoldenPocketBandBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
            strong_lookback=20,
            middle_lookback=25,
            sideways_lookback=30,
            strong_ema_len=5,
            middle_ema_len=5,
            sideways_ema_len=5,
            initial_capital=100000,
            order_fraction=0.3,
        )
        strategy = AutofibGoldenPocketBandBracket(config)
        self.assertEqual(strategy.config.strong_fib_bull, 0.236)
        self.assertIsInstance(config, ManagedStrategyConfig)

    def test_advance_numeric_path(self) -> None:
        config = AutofibGoldenPocketBandBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
            strong_lookback=10,
            middle_lookback=12,
            sideways_lookback=15,
            strong_ema_len=3,
            middle_ema_len=3,
            sideways_ema_len=3,
            initial_capital=100000,
            order_fraction=0.3,
        )
        strategy = AutofibGoldenPocketBandBracket(config)
        close = 50000.0
        for index in range(40):
            close += 1.0
            bar = Bar(
                bar_type=config.bar_type,
                open=Price.from_str(f"{close - 1:.2f}"),
                high=Price.from_str(f"{close + 2:.2f}"),
                low=Price.from_str(f"{close - 2:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("1"),
                ts_event=index + 1,
                ts_init=index + 1,
            )
            strategy._advance(bar, trade=False)
        self.assertIsNotNone(strategy._strong._prev_bull_ema)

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

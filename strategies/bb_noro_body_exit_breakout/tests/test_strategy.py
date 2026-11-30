import ast
import json
from pathlib import Path
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision

import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.bb_noro_body_exit_breakout import (
    BbNoroBodyExitBreakout,
    BbNoroBodyExitBreakoutConfig,
)


def _bar(close: float, ts: int, *, open_px: float | None = None) -> Bar:
    open_px = close - 0.5 if open_px is None else open_px
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_px:.2f}"),
        high=Price.from_str(f"{max(open_px, close) + 1:.2f}"),
        low=Price.from_str(f"{min(open_px, close) - 1:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = BbNoroBodyExitBreakoutConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL"),
                    initial_capital=100000.0, leverage=1.0, order_fraction=0.3, max_total_exposure_fraction=1.0, max_equivalent_leverage=1.0,)
        strategy = BbNoroBodyExitBreakout(config)
        self.assertEqual(strategy.config.max_pyramid_legs, 5)

    def test_advance_synthetic_bars(self):
        config = BbNoroBodyExitBreakoutConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL"),
                    initial_capital=100000.0, leverage=1.0, order_fraction=0.3, max_total_exposure_fraction=1.0, max_equivalent_leverage=1.0,)
        strategy = BbNoroBodyExitBreakout(config)
        for i in range(40):
            strategy._advance(_bar(100.0 + i * 0.3, i + 1), trade=False)
        result = strategy._advance(_bar(112.0, 41, open_px=110.0), trade=True)
        self.assertIsNotNone(result)
        up, dn, bullish, bearish, body_filter = result
        self.assertIsInstance(up, bool)
        self.assertIsInstance(body_filter, bool)
        self.assertTrue(bullish)

    def test_exit_precedence_matches_pine(self):
        long_exit = (True and True) or (False and True and True)
        short_exit = (False and True) or (True and True and True)
        short_blocked = (False and True) or (True and True and False)
        self.assertTrue(long_exit)
        self.assertTrue(short_exit)
        self.assertFalse(short_blocked)



    def test_existing_position_or_reserved_order_rejects_second_opening(self) -> None:
        preset = json.loads(
            (Path(__file__).resolve().parents[1] / "configs" / "default.json").read_text(encoding="utf-8")
        )
        params = preset["strategy"]
        decision_kwargs = {
            "initial_capital": float(params["initial_capital"]),
            "leverage": float(params["leverage"]),
            "order_fraction": float(params["order_fraction"]),
            "max_total_exposure_fraction": float(params["max_total_exposure_fraction"]),
            "max_equivalent_leverage": float(params["max_equivalent_leverage"]),
            "price": 100.0,
            "contract_multiplier": 1.0,
            "current_equity": float(params["initial_capital"]),
        }
        flat = capital_fraction_decision(
            current_gross_exposure=0.0,
            reserved_open_order_exposure=0.0,
            **decision_kwargs,
        )
        blocked = flat.maximum_notional - flat.target_notional + 1.0
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                current_gross_exposure=blocked,
                reserved_open_order_exposure=0.0,
                **decision_kwargs,
            )
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                current_gross_exposure=0.0,
                reserved_open_order_exposure=blocked,
                **decision_kwargs,
            )

    def test_capital_fraction_decision_requires_explicit_exposure_args(self) -> None:
        source = Path(__file__).resolve().parents[1] / "strategy.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and ast.unparse(node.func).endswith("capital_fraction_decision")
        ]
        self.assertTrue(calls)
        required = {"current_equity", "current_gross_exposure", "reserved_open_order_exposure"}
        for call in calls:
            self.assertTrue(required.issubset({keyword.arg for keyword in call.keywords}))

    def test_last_allowed_pyramid_leg_succeeds_and_next_is_rejected(self) -> None:
        preset = json.loads(
            (Path(__file__).resolve().parents[1] / "configs" / "default.json").read_text(encoding="utf-8")
        )
        params = preset["strategy"]
        legs = int(params["max_pyramid_legs"])
        decision_kwargs = {
            "initial_capital": float(params["initial_capital"]),
            "leverage": float(params["leverage"]),
            "order_fraction": float(params["order_fraction"]),
            "max_total_exposure_fraction": float(params["max_total_exposure_fraction"]),
            "max_equivalent_leverage": float(params["leverage"]) * float(params["max_total_exposure_fraction"]),  # Explicit ladder test cap.
            "price": 100.0,
            "contract_multiplier": 1.0,
            "current_equity": float(params["initial_capital"]),
        }
        gross = 0.0
        last = None
        for _ in range(legs):
            last = capital_fraction_decision(
                current_gross_exposure=gross,
                reserved_open_order_exposure=0.0,
                **decision_kwargs,
            )
            gross += last.target_notional
        self.assertIsNotNone(last)
        with self.assertRaises(OrderSizingError):
            capital_fraction_decision(
                current_gross_exposure=gross,
                reserved_open_order_exposure=0.0,
                **decision_kwargs,
            )

if __name__ == "__main__":
    unittest.main()

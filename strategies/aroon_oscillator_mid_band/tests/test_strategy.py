import ast
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision

from strategies.aroon_oscillator_mid_band import AroonOscillatorMidBand, AroonOscillatorMidBandConfig


BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _make_bar(close: float, *, index: int, high: float | None = None, low: float | None = None) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 3_600_000_000_000
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{close - 0.3:.2f}"),
        high=Price.from_str(f"{(high if high is not None else close + 2.0):.2f}"),
        low=Price.from_str(f"{(low if low is not None else close - 2.0):.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100"),
        ts_event=ts,
        ts_init=ts,
    )


def _decision(*, leverage: float, current_gross_exposure: float, reserved_open_order_exposure: float):
    return capital_fraction_decision(
        initial_capital=100_000.0,
        leverage=leverage,
        order_fraction=0.3,
        max_total_exposure_fraction=1.0,
        max_equivalent_leverage=leverage,
        price=100.0,
        contract_multiplier=1.0,
        current_equity=100_000.0,
        current_gross_exposure=current_gross_exposure,
        reserved_open_order_exposure=reserved_open_order_exposure,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = AroonOscillatorMidBandConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
            initial_capital=100000,
            order_fraction=0.3,
        )
        strategy = AroonOscillatorMidBand(config)
        self.assertEqual(strategy.config.length, 19)
        self.assertEqual(strategy.config.stop_loss_pct, 8.0)
        self.assertEqual(strategy.config.max_hold_bars, 24)

    def test_advance_path(self):
        strategy = AroonOscillatorMidBand(
            AroonOscillatorMidBandConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
                length=5,
                initial_capital=100000,
                order_fraction=0.3,
            )
        )
        for i in range(25):
            close = 100.0 + (i % 6) - 3.0
            result = strategy._advance(_make_bar(close, index=i), trade=True)
            if result is not None:
                self.assertEqual(len(result), 4)

    def test_leverage_scales_target_notional(self) -> None:
        one = _decision(leverage=1.0, current_gross_exposure=0.0, reserved_open_order_exposure=0.0)
        two = _decision(leverage=2.0, current_gross_exposure=0.0, reserved_open_order_exposure=0.0)
        self.assertAlmostEqual(two.target_notional, one.target_notional * 2.0)

    def test_existing_position_or_reserved_order_rejects_second_opening(self) -> None:
        with self.assertRaises(OrderSizingError):
            _decision(leverage=1.0, current_gross_exposure=80_000.0, reserved_open_order_exposure=0.0)
        with self.assertRaises(OrderSizingError):
            _decision(leverage=1.0, current_gross_exposure=0.0, reserved_open_order_exposure=80_000.0)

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

    def test_long_stop_hits_close_reduce_only_without_entry_sizing(self) -> None:
        strategy = AroonOscillatorMidBand(
            AroonOscillatorMidBandConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
                initial_capital=100_000,
                order_fraction=0.30,
                stop_loss_pct=5.0,
                max_hold_bars=100,
            ),
        )
        strategy.instrument = object()
        strategy._has_pending = lambda: False
        strategy._advance = lambda bar, trade=True: (True, False, False, False)
        strategy._entry_price = 100.0
        strategy._hold_bars = 1
        entered: list[object] = []
        strategy._qty = lambda price: entered.append(price) or (_ for _ in ()).throw(AssertionError("exit used entry sizing"))
        closed: list[tuple[object, dict[str, object]]] = []
        strategy.close_all_positions = lambda instrument_id, **kwargs: closed.append((instrument_id, kwargs))
        portfolio = SimpleNamespace(
            is_net_long=lambda _instrument_id: True,
            is_net_short=lambda _instrument_id: False,
        )
        with patch.object(type(strategy), "portfolio", new_callable=PropertyMock) as mocked_portfolio:
            mocked_portfolio.return_value = portfolio
            strategy.on_bar(_make_bar(94.0, index=1))
        self.assertEqual(closed, [(strategy.config.instrument_id, {"reduce_only": True})])
        self.assertEqual(strategy._entry_price, 0.0)
        self.assertEqual(entered, [])


if __name__ == "__main__":
    unittest.main()

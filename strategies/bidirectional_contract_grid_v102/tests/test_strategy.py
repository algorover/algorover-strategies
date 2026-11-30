import contextlib
import io
import json
import unittest
from pathlib import Path
from types import SimpleNamespace

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.bidirectional_contract_grid_v102 import BidirectionalContractGridV102
from strategies.bidirectional_contract_grid_v102 import BidirectionalContractGridV102Config
from strategies.bidirectional_contract_grid_v102.strategy import GridLeg
from strategies.bidirectional_contract_grid_v102.strategy import SideState
from strategies.bidirectional_contract_grid_v102.strategy import entry_multiplier
from strategies.bidirectional_contract_grid_v102.strategy import next_entry_price
from strategies.bidirectional_contract_grid_v102.strategy import take_profit_price


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = BidirectionalContractGridV102Config(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-MINUTE-LAST-EXTERNAL"),
            initial_capital=2000.0,
            leverage=1.0,
            order_fraction=0.005,
            max_total_exposure_fraction=0.63,
            max_equivalent_leverage=0.75,
            max_grid_legs_per_side=6,
            take_profit_ratio_pct=1.0,
            add_ratio_pct=1.5,
            reentry_ratio_pct=1.0,
            entry_timeout_minutes=30.0,
            empty_reset_minutes=30.0,
            check_interval_minutes=10.0,
            warmup_days=0,
        )
        strategy = BidirectionalContractGridV102(config)
        self.assertEqual(strategy.config.max_grid_legs_per_side, 6)
        self.assertEqual(strategy.config.take_profit_ratio_pct, 1.0)
        self.assertEqual(strategy.config.add_ratio_pct, 1.5)

    def test_signal_helpers_preserve_both_directions(self) -> None:
        long_side = SideState(is_long=True, next_entry=98.5)
        short_side = SideState(is_long=False, next_entry=101.5)
        self.assertTrue(long_side.entry_triggered(98.5))
        self.assertTrue(short_side.entry_triggered(101.5))
        self.assertEqual(next_entry_price(100.0, 1.5, is_long=True), 98.5)
        self.assertEqual(next_entry_price(100.0, 1.5, is_long=False), 101.49999999999999)
        self.assertEqual(take_profit_price(100.0, 1.0, is_long=True), 101.0)
        self.assertEqual(take_profit_price(100.0, 1.0, is_long=False), 99.0)
        long_leg = GridLeg(100.0, 101.0, 0.001, None)
        short_leg = GridLeg(100.0, 99.0, -0.001, None)
        self.assertTrue(long_side.exit_triggered(101.0, long_leg))
        self.assertTrue(short_side.exit_triggered(99.0, short_leg))

    def test_managed_ladder_is_bounded_after_six_legs(self) -> None:
        self.assertEqual(entry_multiplier(0, 6), 1.0)
        self.assertEqual(entry_multiplier(5, 6), 32.0)
        with self.assertRaisesRegex(ValueError, "inside the configured leg limit"):
            entry_multiplier(6, 6)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values = payload["strategy"]
        config = BidirectionalContractGridV102Config(
            instrument_id=InstrumentId.from_str(values["instrument_id"]),
            bar_type=BarType.from_str(values["bar_type"]),
            initial_capital=values["initial_capital"],
            leverage=values["leverage"],
            order_fraction=values["order_fraction"],
            max_total_exposure_fraction=values["max_total_exposure_fraction"],
            max_equivalent_leverage=values["max_equivalent_leverage"],
            max_grid_legs_per_side=values["max_grid_legs_per_side"],
            take_profit_ratio_pct=values["take_profit_ratio_pct"],
            add_ratio_pct=values["add_ratio_pct"],
            reentry_ratio_pct=values["reentry_ratio_pct"],
            entry_timeout_minutes=values["entry_timeout_minutes"],
            empty_reset_minutes=values["empty_reset_minutes"],
            check_interval_minutes=values["check_interval_minutes"],
            warmup_days=values["warmup_days"],
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertLessEqual(
            config.order_fraction * 2 * (2**config.max_grid_legs_per_side - 1),
            config.max_total_exposure_fraction,
        )
        self.assertEqual(payload["backtest"]["venues"]["BINANCE"]["oms_type"], "HEDGING")

    def test_entry_quantity_audit_uses_local_multiplier(self) -> None:
        quantity, event = _entry_quantity_event(step=0)
        self.assertAlmostEqual(quantity.as_double(), 0.3)
        self.assertEqual(event["event"], "order_sizing.approved")
        self.assertEqual(event["context"]["strategy_size_multiplier"], 1.0)
        self.assertAlmostEqual(event["context"]["target_notional"], 30.0)

        _, doubled = _entry_quantity_event(step=1)
        self.assertEqual(doubled["context"]["strategy_size_multiplier"], 2.0)
        self.assertAlmostEqual(doubled["context"]["target_notional"], 60.0)


class _Qty:
    def __init__(self, value: float) -> None:
        self._value = value

    def as_double(self) -> float:
        return self._value


def _entry_quantity_event(step: int) -> tuple[object, dict]:
    config = SimpleNamespace(
        instrument_id="BTCUSDT-LINEAR.BYBIT",
        initial_capital=3000.0,
        leverage=1.0,
        order_fraction=0.01,
        max_total_exposure_fraction=0.63,
        max_equivalent_leverage=10.0,
        max_grid_legs_per_side=6,
    )
    instrument = SimpleNamespace(
        multiplier=1.0,
        min_quantity=_Qty(0.001),
        min_notional=_Qty(5.0),
        make_qty=lambda raw, round_down: _Qty(int(raw * 1000) / 1000),
    )
    stub = SimpleNamespace(
        config=config,
        instrument=instrument,
        _pending_entries={},
    )
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        quantity = BidirectionalContractGridV102._entry_quantity(stub, 100.0, step)
    lines = [line for line in buffer.getvalue().splitlines() if line.startswith("EDGE_EVENT ")]
    if len(lines) != 1:
        raise AssertionError(f"expected one sizing event, got {lines!r}")
    return quantity, json.loads(lines[0].removeprefix("EDGE_EVENT "))


if __name__ == "__main__":
    unittest.main()

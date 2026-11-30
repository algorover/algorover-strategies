import unittest
from decimal import Decimal

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_breakout_dca_tiered_tp_flip import (
    EmaBreakoutDcaTieredTpFlip,
    EmaBreakoutDcaTieredTpFlipConfig,
)
from strategies.ema_breakout_dca_tiered_tp_flip.strategy import _reduction_order


def _bar(bar_type: BarType, open_: float, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("200.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.config = EmaBreakoutDcaTieredTpFlipConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            ema_length=10,
            bb_length=10,
            macd_short_length=5,
            macd_long_length=8,
            macd_signal_length=3,
            rsi_length=5,
            use_htf_confirmation=False,
        )
        self.strategy = EmaBreakoutDcaTieredTpFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertTrue(self.config.enable_dca)

    def test_partial_reduction_accepts_decimal_net_position(self) -> None:
        self.assertEqual(_reduction_order(Decimal("0.02"), 0.25), (OrderSide.SELL, 0.005))
        self.assertEqual(_reduction_order(Decimal("-0.02"), 0.25), (OrderSide.BUY, 0.005))
        self.assertIsNone(_reduction_order(Decimal("0"), 0.25))

    def test_advance_numeric_path(self) -> None:
        close = 3000.0
        last = None
        for index in range(60):
            close += 40.0 if index % 2 else -25.0
            bar = _bar(
                self.bar_type,
                open_=close - 10.0,
                high=close + 50.0,
                low=close - 50.0,
                close=close,
                ts=index,
            )
            last = self.strategy._advance(bar, trade=False)
        self.assertIsNotNone(last)


if __name__ == "__main__":
    unittest.main()


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402

from strategies.ema_breakout_dca_tiered_tp_flip import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "BTCUSDT-PERP.BINANCE"
SIGNAL_BAR = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return EmaBreakoutDcaTieredTpFlipConfig(**cfg)


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=0.01,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0, units=1.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = EmaBreakoutDcaTieredTpFlip._qty(stub, 100.0, units)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def _unit(cfg) -> float:
    return cfg.initial_capital * cfg.leverage * cfg.order_fraction


def test_sizing_approval_linear_in_leverage_and_units_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    three = _size(_sizing_stub(leverage=3.0, max_equivalent_leverage=5.0))
    _event(capsys)
    six_units = _size(_sizing_stub(), units=6.0)
    _event(capsys)
    cfg = _preset()["strategy"]
    base = cfg["initial_capital"] * cfg["order_fraction"] / 200.0
    assert float(one) == pytest.approx(base, abs=0.01)
    assert float(three) == pytest.approx(3 * base, abs=0.01)
    assert float(six_units) == pytest.approx(6 * base, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "ema-breakout-dca-tiered-tp-flip"


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    if kind == "position":
        kwargs = {"gross": cap}
    elif kind == "reservation":
        kwargs = {"reserved": cap}
    assert _size(stub, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_last_dca_leg_succeeds_and_next_leg_rejected(capsys):
    stub = _sizing_stub()
    # Use an explicit leverage cap for this ladder-boundary scenario.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    unit = _unit(stub.config)
    # Entry (1) + first DCA (2) live: the 6-unit leg fits.
    assert _size(stub, gross=3 * unit, units=6.0) is not None
    assert _event(capsys)["event"] == "order_sizing.approved"
    assert _size(stub, gross=unit, reserved=2 * unit, units=6.0) is not None
    _event(capsys)
    # All 9 units live: another 6-unit leg (a second cycle stacked on top) is rejected.
    assert _size(stub, gross=9 * unit, units=6.0) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def test_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _price(value):
    return SimpleNamespace(as_double=lambda: value)


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=SIGNAL_BAR, high=_price(high), low=_price(low), close=_price(close))


def _bar_stub(*, side=0, signals=(False, False), pending=False, avg=100.0, net=1.0):
    calls = []
    state = {"side": side, "pending": pending, "net": net,
             "positions": [SimpleNamespace(avg_px_open=avg)] if side else []}
    strategy = EmaBreakoutDcaTieredTpFlip(_config(instrument_id=INSTRUMENT))
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=SIGNAL_BAR, instrument=SimpleNamespace(
            make_qty=lambda raw, round_down: Quantity.from_str(f"{int(raw * 1000) / 1000:.3f}")),
        config=strategy.config, _bar_idx=0,
        portfolio=SimpleNamespace(
            is_net_long=lambda i: state["side"] == 1, is_net_short=lambda i: state["side"] == -1,
            net_position=lambda i: Decimal(str(state["net"] * state["side"]))),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        order_factory=SimpleNamespace(market=lambda **kw: kw),
        submit_order=lambda order: calls.append(("submit", order["order_side"], float(order["quantity"]),
                                                 order.get("reduce_only", False))),
        _advance=lambda bar, trade: signals,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", str(i))),
        close_all_positions=lambda i, reduce_only: calls.append(("close", str(i), reduce_only)),
        _enter_fraction=lambda side_, price, units: calls.append(("enter", side_, price, units)),
    )
    for attr, value in vars(strategy).items():
        if attr.startswith("_") and not hasattr(stub, attr):
            setattr(stub, attr, value)
    for name in ("_manage_exits", "_reduce_fraction", "_latch_exit", "_rebuild_trade_state",
                 "_close_then_open", "_open_long", "_open_short", "_maybe_dca", "_reset_trade"):
        setattr(stub, name, MethodType(getattr(EmaBreakoutDcaTieredTpFlip, name), stub))
    stub._exit_pending = False
    stub._deferred_entry = None
    return stub, calls, state


def test_flat_long_signal_enters_one_unit():
    stub, calls, _ = _bar_stub(signals=(True, False))
    EmaBreakoutDcaTieredTpFlip.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0, 1.0)]
    assert stub._vol_stop == pytest.approx(98.5)


def test_dca_legs_use_two_then_six_units_one_per_bar():
    stub, calls, _ = _bar_stub(side=1)
    stub._long_entry, stub._vol_stop, stub._tp1, stub._tp2 = 100.0, 90.0, 200.0, 200.0
    EmaBreakoutDcaTieredTpFlip.on_bar(stub, _market_bar(99.5, 98.5, 98.9))
    assert calls == [("enter", OrderSide.BUY, 98.9, 2.0)] and stub._long_dca == 1
    EmaBreakoutDcaTieredTpFlip.on_bar(stub, _market_bar(98.5, 97.5, 97.9))
    assert calls[-1] == ("enter", OrderSide.BUY, 97.9, 6.0) and stub._long_dca == 2
    EmaBreakoutDcaTieredTpFlip.on_bar(stub, _market_bar(98.5, 95.0, 95.5))
    assert len([c for c in calls if c[0] == "enter"]) == 2


def test_tiered_take_profits_reduce_actual_position_reduce_only():
    stub, calls, _ = _bar_stub(side=1, net=0.4)
    stub._long_entry, stub._vol_stop, stub._tp1, stub._tp2 = 100.0, 98.5, 100.5, 101.0
    EmaBreakoutDcaTieredTpFlip.on_bar(stub, _market_bar(101.2, 100.2, 101.0))
    reductions = [c for c in calls if c[0] == "submit"]
    assert reductions == [("submit", OrderSide.SELL, 0.1, True), ("submit", OrderSide.SELL, 0.2, True)]
    assert stub._vol_stop == 100.0


def test_stop_cancels_closes_reduce_only_and_latches_without_entry():
    stub, calls, state = _bar_stub(side=1, signals=(True, False))
    stub._long_entry, stub._vol_stop, stub._tp1, stub._tp2 = 100.0, 98.5, 200.0, 200.0
    EmaBreakoutDcaTieredTpFlip.on_bar(stub, _market_bar(99.0, 98.5, 98.7))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._vol_stop == 0.0
    state.update(side=0, positions=[], pending=True)
    EmaBreakoutDcaTieredTpFlip.on_bar(stub, _market_bar(99.0, 98.0, 98.7))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    EmaBreakoutDcaTieredTpFlip.on_bar(stub, _market_bar(99.0, 98.0, 98.7))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 98.7, 1.0)


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(side=-1, signals=(True, False))
    stub._short_entry, stub._vol_stop, stub._tp1, stub._tp2 = 100.0, 120.0, 50.0, 50.0
    EmaBreakoutDcaTieredTpFlip.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.0)
    # Still short (or pending): nothing opens.
    stub2, calls2, state2 = _bar_stub(side=-1, signals=(True, False))
    stub2._short_entry, stub2._vol_stop, stub2._tp1, stub2._tp2 = 100.0, 120.0, 50.0, 50.0
    EmaBreakoutDcaTieredTpFlip.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    state2.update(side=0, positions=[], pending=True)
    EmaBreakoutDcaTieredTpFlip.on_position_closed(stub2, SimpleNamespace(instrument_id=stub2.config.instrument_id))
    assert not [c for c in calls2 if c[0] == "enter"]
    state.update(side=0, positions=[])
    EmaBreakoutDcaTieredTpFlip.on_position_closed(stub, SimpleNamespace(instrument_id=stub.config.instrument_id))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0, 1.0)
    assert stub._deferred_entry is None and stub._vol_stop == pytest.approx(98.5)


def test_restart_with_position_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _bar_stub(side=1, avg=200.0)
    EmaBreakoutDcaTieredTpFlip.on_bar(stub, _market_bar(200.5, 199.0, 200.0))
    assert stub._vol_stop == pytest.approx(197.0) and stub._long_entry == 200.0
    assert stub._long_dca == 2 and not calls
    EmaBreakoutDcaTieredTpFlip.on_bar(stub, _market_bar(199.0, 197.0, 197.5))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_short_rebuilds_and_without_avg_latches_close():
    stub, _, _ = _bar_stub(side=-1, avg=100.0)
    EmaBreakoutDcaTieredTpFlip.on_bar(stub, _market_bar(100.5, 99.8, 100.0))
    assert stub._vol_stop == pytest.approx(101.5) and stub._tp1 == pytest.approx(99.5)
    stub2, calls2, state2 = _bar_stub(side=1)
    state2["positions"] = []
    EmaBreakoutDcaTieredTpFlip.on_bar(stub2, _market_bar(100.5, 99.8, 100.0))
    assert calls2 == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_shutdown_cancels_and_closes_reduce_only():
    calls = []
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id=INSTRUMENT), signal_bar_type=SIGNAL_BAR,
        _deferred_entry=(OrderSide.BUY, 1.0),
        cancel_all_orders=lambda i: calls.append(("cancel", str(i))),
        close_all_positions=lambda i, reduce_only: calls.append(("close", str(i), reduce_only)),
        unsubscribe_bars=lambda b: calls.append(("unsubscribe", b)),
    )
    EmaBreakoutDcaTieredTpFlip.on_stop(stub)
    assert calls[:2] == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._deferred_entry is None


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.05},
    {"max_total_exposure_fraction": 1.5, "order_fraction": 0.1},
    {"stop_loss_pct": 0.05},
    {"fixed_sl_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        EmaBreakoutDcaTieredTpFlip(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = EmaBreakoutDcaTieredTpFlip(_config())
    c = strategy.config
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert c.initial_capital == venue["starting_balance"]
    assert c.leverage == venue["default_leverage"] == profile["default_leverage"]
    for variant in preset["backtest"]["venue_variants"].values():
        for v in variant["venues"].values():
            assert v["default_leverage"] == c.leverage
            assert v["starting_balance"] == c.initial_capital
    # Legacy notional_fraction 0.3 split 1/9, 2/9, 6/9.
    assert c.order_fraction * 9 == pytest.approx(0.3)
    assert c.order_fraction * 9 <= c.max_total_exposure_fraction <= 1
    assert profile["shorting_supported"] and profile["benchmark_directionality"] == "long_short"
    assert {d["name"] for d in manifest["parameter_definitions"]} == set(preset["strategy"])
    assert {"position_control", "risk_exit"} <= {r["kind"] for r in manifest["risk_controls"]}

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.momentum_vol_martingale_bracket_flip import (
    MomentumVolMartingaleBracketFlip,
    MomentumVolMartingaleBracketFlipConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = MomentumVolMartingaleBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = MomentumVolMartingaleBracketFlip(config)
        self.assertEqual(strategy.config.momentum_window, 21)

    def test_advance_numeric_path(self) -> None:
        config = MomentumVolMartingaleBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            momentum_window=5,
        )
        strategy = MomentumVolMartingaleBracketFlip(config)
        bar_type = config.bar_type
        close = 100.0
        for index in range(20):
            close += 2.0
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{close - 1:.2f}"),
                high=Price.from_str(f"{close + 1:.2f}"),
                low=Price.from_str(f"{close - 1:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("1"),
                ts_event=index + 1,
                ts_init=index + 1,
            )
            strategy._advance(bar, trade=False)
        self.assertTrue(strategy._momentum_sma.initialized)
        self.assertEqual(len(strategy._close_history), 5)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.momentum_vol_martingale_bracket_flip import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "BTCUSDT-PERP.BINANCE"
Cls = strategy_module.MomentumVolMartingaleBracketFlip
CfgCls = strategy_module.MomentumVolMartingaleBracketFlipConfig


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *args, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = Cls._qty(stub, 100.0, *args)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=2.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=2.0))
    _event(capsys)
    assert one == pytest.approx(100000.0 * 1.0 * 0.3 / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(100000.0 * 2.0 * 0.3 / (100.0 * 2.0), abs=0.01)
    assert two > one
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "momentum-vol-martingale-bracket-flip"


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


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return CfgCls(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.4},
    {"max_lot_multiplier": 2.7},
    {"max_total_exposure_fraction": 1.2},
    {"hard_stop_loss_pct": 100.0},
    {"stop_loss_pct": 0.05},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Cls(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Cls(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is True
    # Legacy notional_fraction 0.3 at venue leverage 1.
    notional = strategy.config.initial_capital * strategy.config.leverage * strategy.config.order_fraction
    assert notional == pytest.approx(30000.0)
    assert notional >= 100.0  # venue minimum notional
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ("stop_loss_pct", "hard_stop_loss_pct"):
        assert definitions[name]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


def test_largest_martingale_multiplier_fits_and_larger_is_rejected(capsys):
    stub = _sizing_stub()
    # Exercise this ladder boundary with an explicit current-core leverage cap.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    cfg = stub.config
    top = _size(stub, cfg.max_lot_multiplier)
    event = _event(capsys)
    assert event["event"] == "order_sizing.approved"
    assert top == pytest.approx(cfg.initial_capital * cfg.order_fraction * cfg.max_lot_multiplier / 200.0, abs=0.01)
    over = cfg.max_total_exposure_fraction / cfg.order_fraction + 0.01
    assert _size(stub, over) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def _bar_stub(*, side=0, pending=False, avg_px_open=100.0, positions=None, state_value=None,
              tp=0.0, sl=0.0, lot=1.0):
    calls = []
    state = {"side": side, "pending": pending, "advance": state_value,
             "positions": ([SimpleNamespace(avg_px_open=avg_px_open)] if side else [])
             if positions is None else positions}
    cfg = {**_preset()["strategy"], "instrument_id": INSTRUMENT}
    stub = SimpleNamespace(
        id="S-1", config=SimpleNamespace(**cfg), signal_bar_type="BT", instrument=object(),
        _tp_price=tp, _sl_price=sl, _lot_multiplier=lot,
        _advance=lambda bar, trade: calls.append(("signal",)) or state["advance"],
        portfolio=SimpleNamespace(is_net_long=lambda i: state["side"] == 1,
                                  is_net_short=lambda i: state["side"] == -1),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda s, price: calls.append(("enter", s, price)),
    )
    for name in ("_latch_exit", "_avg_entry_price", "_on_exit", "_reverse", "_clear_brackets",
                 "_set_brackets_long", "_set_brackets_short"):
        setattr(stub, name, MethodType(getattr(Cls, name), stub))
    return stub, calls, state


def _bar(high, low, close):
    return SimpleNamespace(bar_type="BT",
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


LONG = {"long_condition": True, "short_condition": False}
SHORT = {"long_condition": False, "short_condition": True}


def _orders(calls):
    return [c for c in calls if c[0] != "signal"]


def test_flat_signal_sets_brackets_and_enters():
    stub, calls, _ = _bar_stub(state_value=LONG)
    Cls.on_bar(stub, _bar(100.5, 99.5, 100.0))
    assert _orders(calls) == [("enter", OrderSide.BUY, 100.0)]
    assert stub._tp_price == pytest.approx(105.0) and stub._sl_price == pytest.approx(98.0)


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(side=1, state_value=SHORT, tp=105.0, sl=98.0, avg_px_open=101.0)
    Cls.on_bar(stub, _bar(100.5, 99.5, 100.0))
    assert _orders(calls) == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.SELL, 100.0)
    assert stub._lot_multiplier == 2.0  # losing exit doubles, capped at max_lot_multiplier
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (OrderSide.SELL, 100.0)
    state.update(side=0, pending=True)
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (OrderSide.SELL, 100.0)
    state["pending"] = False
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.SELL, 100.0)
    assert stub._tp_price == pytest.approx(95.0) and stub._sl_price == pytest.approx(102.0)


def test_martingale_multiplier_is_capped():
    stub, _, _ = _bar_stub(side=1, avg_px_open=101.0, lot=2.0)
    Cls._on_exit(stub, 100.0, is_long=True)
    assert stub._lot_multiplier == 2.0
    Cls._on_exit(stub, 102.0, is_long=True)
    assert stub._lot_multiplier == 1.0


def test_hard_stop_from_average_entry_latches_even_when_brackets_reanchor():
    # Bracket stop re-anchored far below; hard 10% stop from avg entry still fires.
    stub, calls, state = _bar_stub(side=1, avg_px_open=100.0, state_value=LONG, tp=200.0, sl=50.0)
    Cls.on_bar(stub, _bar(95.0, 90.01, 91.0))
    assert _orders(calls) == []
    Cls.on_bar(stub, _bar(95.0, 90.0, 91.0))
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    state.update(side=0, positions=[], pending=True)
    Cls.on_bar(stub, _bar(92.0, 90.0, 91.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    Cls.on_bar(stub, _bar(92.0, 90.0, 91.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 91.0)


def test_short_hard_stop_uses_scaled_boundary():
    stub, calls, _ = _bar_stub(side=-1, avg_px_open=100.0, state_value=SHORT, tp=10.0, sl=500.0)
    Cls.on_bar(stub, _bar(109.99, 100.0, 105.0))
    assert _orders(calls) == []
    Cls.on_bar(stub, _bar(110.0, 100.0, 105.0))
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_with_unset_brackets_is_closed():
    stub, calls, _ = _bar_stub(side=-1, avg_px_open=100.0, state_value=SHORT)
    Cls.on_bar(stub, _bar(100.5, 99.5, 100.0))
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restart_without_position_record_is_closed():
    stub, calls, _ = _bar_stub(side=1, positions=[], state_value=None)
    Cls.on_bar(stub, _bar(100.5, 99.5, 100.0))
    assert _orders(calls) == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True

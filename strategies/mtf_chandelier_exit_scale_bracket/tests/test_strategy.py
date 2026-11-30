import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.mtf_chandelier_exit_scale_bracket import (
    MtfChandelierExitScaleBracket,
    MtfChandelierExitScaleBracketConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = MtfChandelierExitScaleBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        self.assertEqual(int(config.atr_period), 4)
        self.assertEqual(int(config.htf_atr_period), 22)
        strategy = MtfChandelierExitScaleBracket(config)
        self.assertEqual(strategy._ltf.atr_period, 4)
        self.assertEqual(strategy._daily.atr_period, 22)
        self.assertEqual(strategy._weekly.atr_period, 22)

    def test_ltf_advance_path(self):
        config = MtfChandelierExitScaleBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            atr_period=5,
        )
        strategy = MtfChandelierExitScaleBracket(config)
        bar_type = config.bar_type
        last = None
        for i in range(25):
            close = 100.0 + (i % 7) * 0.8
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{close - 0.2:.2f}"),
                high=Price.from_str(f"{close + 1.5:.2f}"),
                low=Price.from_str(f"{close - 1.5:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("100"),
                ts_event=i + 1,
                ts_init=i + 1,
            )
            last = strategy._advance_ltf(bar, trade=True)
        if last is not None:
            self.assertIn(last.direction, (-1, 1))


# --- Strategy Refactor V3 contract -------------------------------------------------
import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId  # noqa: E402

from strategies.mtf_chandelier_exit_scale_bracket import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
CLS = strategy_module.MtfChandelierExitScaleBracket
SLUG = "mtf-chandelier-exit-scale-bracket"
V3_INSTRUMENT = "ETHUSDT-PERP.BINANCE"
V3_BAR = BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = CLS._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    cfg = _preset()["strategy"]
    assert one == pytest.approx(cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(2 * cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG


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
    return strategy_module.MtfChandelierExitScaleBracketConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {'order_fraction': 0.5},
    {'max_total_exposure_fraction': 1.5},
    {'leverage': 0.5},
    {'stop_loss_pct': 0.001},
    {'stop_loss_pct': 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = CLS(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}




OTHER_BAR = BarType.from_str(V3_INSTRUMENT + "-12-HOUR-LAST-EXTERNAL")
BOUND = ("_stop_hit", "_latch_exit", "_is_flat", "_strategy_entry", "_bracket_hit", "_restore_brackets", "_restore_bracket", "_restore_take_profit", "_restore_stops", "_restore_stop", "_stop_breached", "_take_profits", "_arm_brackets", "_restore_exits", "_bracket_levels", "_brackets_hit", "_update_trail",
         "_manage_brackets", "_manage_exits", "_arm_brackets", "_restore_exits", "_arm_bracket", "_arm_entry", "_clear_brackets",
         "_clear_bracket", "_reset_position_state", "_open", "_risk_exit", "_partial_close")


def _v3stub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None, **attrs):
    calls = []
    positions = ([SimpleNamespace(avg_px_open=avg_px_open, quantity=10.0, is_long=long)]
                 if (long or short) else [])
    state = {"positions": positions if open_positions is None else open_positions,
             "pending": pending, "long": long, "short": short}
    cfg = {**_preset()["strategy"], "instrument_id": V3_INSTRUMENT}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=V3_BAR,
        instrument=SimpleNamespace(make_qty=lambda raw, round_down=True: raw),
        config=SimpleNamespace(**cfg),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        submit_order=lambda order: calls.append(("submit", order)),
        order_factory=SimpleNamespace(market=lambda **kw: kw),
    )
    stub._enter = lambda side, price: calls.append(("enter", side, price))
    for name in BOUND:
        if hasattr(CLS, name):
            setattr(stub, name, MethodType(getattr(CLS, name), stub))
    for key, value in attrs.items():
        setattr(stub, key, value)
    return stub, calls, state


def _mbar(high, low, close, bar_type=None):
    value = lambda v: SimpleNamespace(as_double=lambda: v)
    return SimpleNamespace(bar_type=bar_type or V3_BAR, high=value(high), low=value(low),
                           close=value(close), open=value(close), volume=value(1.0), ts_event=0)


def _closed():
    return SimpleNamespace(instrument_id=V3_INSTRUMENT)


LATCHED = [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


NO_SIG = SimpleNamespace(buy=False, sell=False, direction=1)
LONG_SIG = SimpleNamespace(buy=True, sell=False, direction=1)
SHORT_SIG = SimpleNamespace(buy=False, sell=True, direction=-1)
LONG_STOP, SHORT_STOP = 95.0, 105.0


def _fstub(signals=NO_SIG, **kw):
    direction = -1 if signals.sell else 1
    stub, calls, state = _v3stub(daily_bar_type=OTHER_BAR, weekly_bar_type=OTHER_BAR,
                                 _advance_ltf=lambda bar, trade: signals, _daily_dir=direction,
                                 _weekly_dir=direction, _pos_side=0, _stop_price=0.0, _entry_price=0.0,
                                 _entry_qty=0.0, _tp1=0.0, _tp2=0.0, _tp3=0.0, _tp1_done=False,
                                 _tp2_done=False, _tp3_done=False, **kw)
    stub._partial_close = MethodType(CLS._partial_close, stub)
    return stub, calls, state


def test_flat_long_signal_enters():
    stub, calls, _ = _fstub(signals=LONG_SIG)
    CLS.on_bar(stub, _mbar(100.01, 99.99, 100.0))
    assert calls[0] == ("enter", OrderSide.BUY, 100.0)


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _fstub(short=True, signals=LONG_SIG)
    CLS.on_bar(stub, _mbar(100.01, 99.99, 100.0))
    assert calls == [("close", V3_INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.0)
    state["positions"] = []
    state["short"] = False
    CLS.on_position_closed(stub, _closed())
    assert calls[1] == ("enter", OrderSide.BUY, 100.0) and stub._deferred_entry is None


def test_deferred_reversal_not_opened_while_exposed_or_pending():
    stub, calls, state = _fstub(long=True, signals=SHORT_SIG)
    CLS.on_bar(stub, _mbar(100.01, 99.99, 100.0))
    assert calls == [("close", V3_INSTRUMENT, True)]
    CLS.on_position_closed(stub, _closed())
    assert not [c for c in calls if c[0] == "enter"]
    state["positions"] = []
    state["pending"] = True
    stub._deferred_entry = (OrderSide.SELL, 100.0)
    CLS.on_position_closed(stub, _closed())
    assert not [c for c in calls if c[0] == "enter"]


def test_long_loss_exit_latches_without_reversal():
    stub, calls, _ = _fstub(long=True, signals=SHORT_SIG, avg_px_open=100.0)
    CLS.on_bar(stub, _mbar(100.0, LONG_STOP, LONG_STOP))
    assert calls[:2] == LATCHED and stub._exit_pending is True and stub._deferred_entry is None
    assert not [c for c in calls if c[0] == "enter"]


def test_short_loss_exit_boundary():
    stub, calls, _ = _fstub(short=True, avg_px_open=100.0)
    CLS.on_bar(stub, _mbar(SHORT_STOP - 0.01, SHORT_STOP - 0.01, SHORT_STOP - 0.01))
    assert calls == []
    CLS.on_bar(stub, _mbar(SHORT_STOP, SHORT_STOP, SHORT_STOP))
    assert calls[:2] == LATCHED


def test_restart_position_without_strategy_record_is_latched_closed():
    stub, calls, _ = _fstub(long=True, open_positions=[])
    CLS.on_bar(stub, _mbar(100.01, 99.99, 100.0))
    assert calls[:2] == LATCHED and stub._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _fstub(pending=True, signals=LONG_SIG)
    stub._exit_pending = True
    CLS.on_bar(stub, _mbar(100.01, 99.99, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    CLS.on_bar(stub, _mbar(100.01, 99.99, 100.0))
    assert stub._exit_pending is False and ("enter", OrderSide.BUY, 100.0) in calls


def test_same_side_signal_does_not_add():
    stub, calls, _ = _fstub(long=True, signals=LONG_SIG)
    CLS.on_bar(stub, _mbar(100.01, 99.99, 100.0))
    assert not [c for c in calls if c[0] == "enter"]


def test_restart_rebuilds_stop_and_ladder_from_avg_px_open():
    stub, calls, _ = _fstub(long=True, avg_px_open=200.0)
    CLS.on_bar(stub, _mbar(200.5, 190.01, 200.0))
    assert stub._stop_price == pytest.approx(190.0) and stub._tp1 == pytest.approx(210.0)
    assert stub._pos_side == 1 and stub._entry_qty == 10.0 and calls == []
    CLS.on_bar(stub, _mbar(200.5, 190.0, 195.0))
    assert calls == LATCHED


def test_take_profit_clip_is_reduce_only_partial():
    stub, calls, _ = _fstub(long=True, avg_px_open=100.0)
    CLS.on_bar(stub, _mbar(105.0, 100.0, 104.0))
    submits = [c[1] for c in calls if c[0] == "submit"]
    assert len(submits) == 1 and submits[0]["reduce_only"] is True
    assert submits[0]["order_side"] == OrderSide.SELL and submits[0]["quantity"] == pytest.approx(1.0)
    assert stub._tp1_done is True and not [c for c in calls if c[0] == "close"]


def test_ce_flip_signal_closes_without_hf_alignment():
    stub, calls, _ = _fstub(long=True, signals=SHORT_SIG)
    stub._daily_dir = stub._weekly_dir = 1
    CLS.on_bar(stub, _mbar(100.01, 99.99, 100.0))
    assert calls == [("close", V3_INSTRUMENT, True)] and stub._deferred_entry is None


if __name__ == "__main__":
    unittest.main()

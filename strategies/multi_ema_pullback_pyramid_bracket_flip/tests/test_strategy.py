import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.multi_ema_pullback_pyramid_bracket_flip import (
    MultiEmaPullbackPyramidBracketFlip,
    MultiEmaPullbackPyramidBracketFlipConfig,
)


def _bar(bar_type: BarType, close: float, ts: int, *, low: float | None = None, high: float | None = None) -> Bar:
    lo = low if low is not None else close - 20.0
    hi = high if high is not None else close + 20.0
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{hi:.2f}"),
        low=Price.from_str(f"{lo:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("ETHUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")
        self.config = MultiEmaPullbackPyramidBracketFlipConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            ema_fast_length=3,
            ema_mid_length=5,
            ema_slow_length=6,
            ema_trend_a_length=8,
            ema_trend_b_length=10,
            stop_lookback=4,
            pullback_window=6,
            warmup_days=30,
        )
        self.strategy = MultiEmaPullbackPyramidBracketFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.order_fraction, 0.06)

    def test_advance_numeric_path(self) -> None:
        close = 3000.0
        for index in range(10 + 15):
            close += 30.0
            bar = _bar(self.bar_type, close, index + 1)
            state = self.strategy._advance(bar, trade=True)
            if index >= 10 + 2:
                self.assertIsNotNone(state)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.multi_ema_pullback_pyramid_bracket_flip import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
Cls = strategy_module.MultiEmaPullbackPyramidBracketFlip
CfgCls = strategy_module.MultiEmaPullbackPyramidBracketFlipConfig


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
    assert one == pytest.approx(100000.0 * 1.0 * 0.06 / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(100000.0 * 2.0 * 0.06 / (100.0 * 2.0), abs=0.01)
    assert two > one
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "multi-ema-pullback-pyramid-bracket-flip"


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


@pytest.mark.parametrize("overrides", [{"max_total_exposure_fraction": 0.29}, {"order_fraction": 0.071}, {"max_total_exposure_fraction": 1.2}, {"max_pyramid_legs": 7}])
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
    # Legacy account-balance notional_fraction 0.30 split into five legs at the original venue leverage 1.
    notional = strategy.config.initial_capital * strategy.config.leverage * strategy.config.order_fraction
    assert notional == pytest.approx(6000.0)
    assert notional >= 20.0  # venue minimum notional
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ():
        assert definitions[name]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


def test_last_allowed_leg_succeeds_and_next_leg_rejected(capsys):
    stub = _sizing_stub()
    # Exercise this ladder boundary with an explicit current-core leverage cap.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    leg = stub.config.initial_capital * stub.config.leverage * stub.config.order_fraction
    legs = 5
    assert _size(stub, gross=leg * (legs - 1)) is not None
    assert _event(capsys)["event"] == "order_sizing.approved"
    assert _size(stub, gross=leg * legs) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert _size(stub, gross=leg * (legs - 1), reserved=leg) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def _state(**kw):
    base = {"long_entry": False, "short_entry": False, "close_all_long": False, "close_all_short": False}
    base.update(kw)
    return base


class _Qty(float):
    def as_double(self):
        return float(self)


def _bar_stub(*, side=0, pending=False, state=None, qty=2.0, position_qty=None):
    calls = []
    st = {"side": side, "pending": pending, "state": state or _state(), "qty": qty}
    cfg = {**_preset()["strategy"], "instrument_id": INSTRUMENT, "max_pyramid_legs": 5,
           "min_bars_between_legs": 50}
    stub = SimpleNamespace(
        id="S-1", config=SimpleNamespace(**cfg), signal_bar_type="BT",
        instrument=SimpleNamespace(make_qty=lambda raw, round_down: _Qty(raw)),
        _exit_pending=False, _deferred_entry=None, _side=None, _long_legs=[], _short_legs=[],
        _last_long_entry_bar=-10_000, _last_short_entry_bar=-10_000, _bar_index=100,
        _lows=[95.0, 97.0], _highs=[103.0, 105.0],
        portfolio=SimpleNamespace(is_net_long=lambda i: st["side"] > 0,
                                  is_net_short=lambda i: st["side"] < 0),
        cache=SimpleNamespace(positions_open=lambda **kw: [SimpleNamespace(quantity=position_qty or 10.0)]
                              if st["side"] else []),
        _advance=lambda bar, trade: st["state"],
        _has_pending=lambda: st["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        submit_order=lambda order: calls.append(("submit", order)),
        order_factory=SimpleNamespace(market=lambda **kw: kw),
        _qty=lambda price: calls.append(("size", price)) or st["qty"],
    )
    for name in ("_latch_exit", "_reverse", "_open_leg", "_legs_match", "_can_add_leg",
                 "_manage_legs", "_reduce"):
        setattr(stub, name, MethodType(getattr(Cls, name), stub))
    return stub, calls, st


def _sbar(high, low, close):
    return SimpleNamespace(bar_type="BT",
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_flat_long_entry_opens_sized_leg_with_source_bracket():
    stub, calls, _ = _bar_stub(state=_state(long_entry=True))
    Cls.on_bar(stub, _sbar(101.0, 99.0, 100.0))
    assert calls[0] == ("size", 100.0)
    assert calls[1][1]["order_side"] == OrderSide.BUY and calls[1][1]["quantity"] == 2.0
    leg = stub._long_legs[0]
    assert (leg.stop_price, leg.tp_price, leg.quantity) == (95.0, 105.0, 2.0)
    assert stub._side == "long"


def test_pyramid_stops_at_source_leg_limit():
    stub, calls, st = _bar_stub(state=_state(long_entry=True))
    for _ in range(7):
        Cls.on_bar(stub, _sbar(101.0, 99.0, 100.0))
        st["side"] = 1
        stub._bar_index += 60
    assert len(stub._long_legs) == 5
    assert len([c for c in calls if c[0] == "size"]) == 5


def test_leg_target_and_stop_sell_leg_quantity_reduce_only_then_latch():
    stub, calls, st = _bar_stub(side=1, state=_state())
    stub._side = "long"
    stub._long_legs.append(strategy_module._VirtualLeg(100.0, 95.0, 105.0, 2.0))
    Cls.on_bar(stub, _sbar(105.0, 99.0, 104.0))
    order = calls[-1][1]
    assert order["order_side"] == OrderSide.SELL and order["reduce_only"] is True
    assert order["quantity"] == 1.0
    Cls.on_bar(stub, _sbar(101.0, 95.0, 96.0))
    assert calls[-3][1]["quantity"] == 1.0 and calls[-3][1]["reduce_only"] is True
    assert calls[-2:] == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._long_legs == []
    st.update(side=0, pending=True, state=_state(long_entry=True))
    Cls.on_bar(stub, _sbar(101.0, 99.0, 100.0))
    assert not [c for c in calls if c[0] == "size"]
    st["pending"] = False
    Cls.on_bar(stub, _sbar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1][0] == "submit"


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, st = _bar_stub(side=1, state=_state(short_entry=True))
    stub._side = "long"
    stub._long_legs.append(strategy_module._VirtualLeg(100.0, 90.0, 110.0, 2.0))
    Cls.on_bar(stub, _sbar(101.0, 99.0, 100.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.SELL, 100.0, 105.0)
    deferred = stub._deferred_entry
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "size"]
    stub._deferred_entry = deferred
    st.update(side=0, pending=True)
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "size"]
    stub._deferred_entry = deferred
    st["pending"] = False
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1][1]["order_side"] == OrderSide.SELL
    assert stub._side == "short" and stub._short_legs[0].stop_price == 105.0


def test_restart_position_without_recorded_legs_is_closed():
    stub, calls, _ = _bar_stub(side=-1, state=_state(short_entry=True))
    Cls.on_bar(stub, _sbar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True

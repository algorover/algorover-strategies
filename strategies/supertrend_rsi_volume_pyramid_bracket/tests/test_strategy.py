import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.supertrend_rsi_volume_pyramid_bracket import (
    SupertrendRsiVolumePyramidBracket,
    SupertrendRsiVolumePyramidBracketConfig,
)


def _bar(
    bar_type: BarType,
    open_: float,
    high: float,
    low: float,
    close: float,
    volume: float,
    ts: int,
) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str(f"{volume:.4f}"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.config = SupertrendRsiVolumePyramidBracketConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            supertrend_atr_length=5,
            rsi_length=5,
        )
        self.strategy = SupertrendRsiVolumePyramidBracket(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.max_pyramid_legs, 3)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        volume = 1000.0
        for index in range(30):
            close += 500.0 if index % 2 else -300.0
            volume += 50.0
            open_ = close - 100.0 if index % 2 else close + 100.0
            bar = _bar(self.bar_type, open_, close + 200.0, close - 200.0, close, volume, index)
            self.strategy._advance(bar, trade=False)


if __name__ == "__main__":
    unittest.main()


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.supertrend_rsi_volume_pyramid_bracket import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
Cls = strategy_module.SupertrendRsiVolumePyramidBracket
CfgCls = strategy_module.SupertrendRsiVolumePyramidBracketConfig


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = Cls._qty(stub, 100.0)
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
    assert one == pytest.approx(100000.0 * 1.0 * 0.1 / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(100000.0 * 2.0 * 0.1 / (100.0 * 2.0), abs=0.01)
    assert two > one
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "supertrend-rsi-volume-pyramid-bracket"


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


def test_last_allowed_leg_succeeds_and_next_leg_rejected(capsys):
    stub = _sizing_stub()
    # Exercise this ladder boundary with an explicit current-core leverage cap.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    leg = stub.config.initial_capital * stub.config.leverage * stub.config.order_fraction
    legs = stub.config.max_pyramid_legs
    assert _size(stub, gross=leg * (legs - 1)) is not None
    assert _event(capsys)["event"] == "order_sizing.approved"
    assert _size(stub, gross=leg * legs) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert _size(stub, gross=leg * (legs - 1), reserved=leg) is None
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


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return CfgCls(**cfg)


@pytest.mark.parametrize("overrides", [
    {"max_total_exposure_fraction": 0.25}, {"max_pyramid_legs": 4},
    {"max_total_exposure_fraction": 1.2}, {"order_fraction": 0.2},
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
    for variant in preset["backtest"]["venue_variants"].values():
        for venue in variant["venues"].values():
            assert venue["default_leverage"] == strategy.config.leverage
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is True
    # Legacy account-balance notional_fraction 0.30 over 3 legs at the original venue leverage 1.
    legs = strategy.config.max_pyramid_legs
    notional = strategy.config.initial_capital * strategy.config.leverage * strategy.config.order_fraction
    assert notional * legs == pytest.approx(30000.0)
    assert strategy.config.order_fraction * legs <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


def test_bracket_exit_hit_and_missing_bracket():
    hit = strategy_module.bracket_exit_hit
    assert hit(1, 105.0, 90.0, 1, 90.0, 120.0)
    assert hit(1, 120.0, 95.0, 1, 90.0, 120.0)
    assert not hit(1, 119.0, 90.01, 1, 90.0, 120.0)
    assert hit(-1, 110.0, 95.0, -1, 110.0, 80.0)
    assert not hit(-1, 109.0, 81.0, -1, 110.0, 80.0)
    assert hit(1, 100.0, 100.0, 0, 0.0, 0.0)  # restart: no recorded bracket
    assert hit(-1, 100.0, 100.0, 1, 90.0, 120.0)
    assert not hit(0, 100.0, 100.0, 0, 0.0, 0.0)


def _bar_stub(*, side=0, pending=False, signals=(False, False), bracket=(0, 0.0, 0.0), legs=0):
    calls = []
    state = {"side": side, "pending": pending, "signals": signals}
    cfg = {**_preset()["strategy"], "instrument_id": INSTRUMENT}
    stub = SimpleNamespace(
        id="S-1", config=SimpleNamespace(**cfg), instrument=object(), signal_bar_type="BT",
        _exit_pending=False, _deferred_entry=None,
        _bracket_side=bracket[0], _stop_price=bracket[1], _take_profit_price=bracket[2],
        _leg_count=legs, _st=SimpleNamespace(supertrend=95.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: state["side"] > 0,
                                  is_net_short=lambda i: state["side"] < 0),
        _advance=lambda bar, trade: state["signals"],
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda s, price: calls.append(("enter", s, price)) or True,
    )
    for name in ("_latch_exit", "_reverse", "_enter_leg", "_arm_brackets", "_clear_brackets"):
        setattr(stub, name, MethodType(getattr(Cls, name), stub))
    return stub, calls, state


def _stub_bar(high, low, close=100.0):
    return SimpleNamespace(bar_type="BT",
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_pyramid_adds_up_to_source_leg_limit():
    stub, calls, state = _bar_stub(signals=(True, False))
    Cls.on_bar(stub, _stub_bar(100.5, 99.5))
    assert calls == [("enter", OrderSide.BUY, 100.0)] and stub._leg_count == 1
    assert stub._bracket_side == 1 and stub._stop_price == 95.0 and stub._take_profit_price == 105.0
    state["side"] = 1
    Cls.on_bar(stub, _stub_bar(100.5, 99.5))
    Cls.on_bar(stub, _stub_bar(100.5, 99.5))
    assert stub._leg_count == 3 and len(calls) == 3
    Cls.on_bar(stub, _stub_bar(100.5, 99.5))
    assert stub._leg_count == 3 and len(calls) == 3  # fourth leg is never submitted


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(side=1, signals=(False, True), bracket=(1, 90.0, 120.0), legs=2)
    Cls.on_bar(stub, _stub_bar(100.5, 99.5))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry[0] == OrderSide.SELL and stub._leg_count == 0
    deferred = stub._deferred_entry
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]  # still long
    stub._deferred_entry = deferred
    state.update(side=0, pending=True)
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]  # pending order
    stub._deferred_entry = deferred
    state["pending"] = False
    Cls.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.SELL, 100.0)
    assert stub._leg_count == 1 and stub._bracket_side == -1


def test_bracket_stop_closes_reduce_only_and_latches_until_flat():
    stub, calls, state = _bar_stub(side=1, bracket=(1, 90.0, 120.0), legs=1)
    Cls.on_bar(stub, _stub_bar(119.0, 90.01))
    assert calls == []
    Cls.on_bar(stub, _stub_bar(100.0, 90.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    state.update(side=0, pending=True, signals=(True, False))
    Cls.on_bar(stub, _stub_bar(100.5, 99.5))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    Cls.on_bar(stub, _stub_bar(100.5, 99.5))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_restart_without_recorded_bracket_is_closed():
    stub, calls, _ = _bar_stub(side=-1, bracket=(0, 0.0, 0.0))
    Cls.on_bar(stub, _stub_bar(100.5, 99.5))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True

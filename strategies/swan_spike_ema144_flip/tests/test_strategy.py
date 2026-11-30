import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.swan_spike_ema144_flip import SwanSpikeEma144Flip, SwanSpikeEma144FlipConfig

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")


def _make_bar(close: float, *, index: int, spread: float = 1.0) -> Bar:
    ts = int(datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 3_600_000_000_000
    px = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=BAR_TYPE,
        open=px,
        high=Price.from_str(f"{close + spread:.2f}"),
        low=Price.from_str(f"{close - spread:.2f}"),
        close=px,
        volume=Quantity.from_str("10.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = SwanSpikeEma144FlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = SwanSpikeEma144Flip(config)
        self.assertEqual(strategy.config.order_fraction, 0.30)

    def test_advance_warmup_path(self):
        config = SwanSpikeEma144FlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        strategy = SwanSpikeEma144Flip(config)
        for index in range(1, 200):
            strategy._advance(_make_bar(100.0 + index * 0.05, index=index), trade=False)
        result = strategy._advance(_make_bar(110.0, index=9999), trade=True)
        self.assertIsNotNone(result)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.swan_spike_ema144_flip import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
Cls = strategy_module.SwanSpikeEma144Flip
CfgCls = strategy_module.SwanSpikeEma144FlipConfig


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
    assert one == pytest.approx(100000.0 * 1.0 * 0.3 / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(100000.0 * 2.0 * 0.3 / (100.0 * 2.0), abs=0.01)
    assert two > one
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "swan-spike-ema144-flip"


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
    {"max_total_exposure_fraction": 0.8}, {"max_pyramid_legs": 4},
    {"max_total_exposure_fraction": 1.2}, {"stop_loss_pct": 0.05}, {"stop_loss_pct": 100.0},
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
    notional = strategy.config.initial_capital * strategy.config.leverage * strategy.config.order_fraction
    assert notional == pytest.approx(30000.0)  # legacy notional_fraction 0.30 per leg
    legs = strategy.config.max_pyramid_legs
    assert strategy.config.order_fraction * legs <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


def test_stop_loss_hit_boundaries():
    hit = strategy_module.stop_loss_hit
    assert hit(1, 101.0, 90.0, 100.0, 10.0)
    assert not hit(1, 101.0, 90.01, 100.0, 10.0)
    assert hit(-1, 110.0, 99.0, 100.0, 10.0)
    assert not hit(-1, 109.99, 99.0, 100.0, 10.0)
    assert not hit(0, 200.0, 1.0, 100.0, 10.0)
    assert not hit(1, 101.0, 1.0, 0.0, 10.0)


def _bar_stub(*, side=0, pending=False, signals=(False, False, False, False), average=100.0, legs=(0, 0)):
    calls = []
    state = {"side": side, "pending": pending, "signals": signals}
    cfg = {**_preset()["strategy"], "instrument_id": INSTRUMENT}
    stub = SimpleNamespace(
        id="S-1", config=SimpleNamespace(**cfg), instrument=object(), signal_bar_type="BT",
        _exit_pending=False, _deferred_entry=None, _long_legs=legs[0], _short_legs=legs[1],
        portfolio=SimpleNamespace(is_net_long=lambda i: state["side"] > 0,
                                  is_net_short=lambda i: state["side"] < 0,
                                  is_flat=lambda i: state["side"] == 0),
        _advance=lambda bar, trade: state["signals"],
        _average_entry=lambda: average if state["side"] else 0.0,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda s, price: calls.append(("enter", s, price)) or _fill(s),
    )

    def _fill(order_side):  # market entries fill immediately in the engine
        state["side"] = 1 if order_side == OrderSide.BUY else -1
        return True

    for name in ("_latch_exit", "_close_position", "_open_or_defer", "_enter_leg"):
        setattr(stub, name, MethodType(getattr(Cls, name), stub))
    return stub, calls, state


def _stub_bar(high=100.5, low=99.5, close=100.0):
    return SimpleNamespace(bar_type="BT",
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_pyramid_adds_up_to_source_leg_limit():
    stub, calls, state = _bar_stub(signals=(True, False, False, False))
    Cls.on_bar(stub, _stub_bar())
    assert calls == [("enter", OrderSide.BUY, 100.0)] and stub._long_legs == 1
    Cls.on_bar(stub, _stub_bar())
    Cls.on_bar(stub, _stub_bar())
    assert stub._long_legs == 3 and len(calls) == 3
    Cls.on_bar(stub, _stub_bar())
    assert stub._long_legs == 3 and len(calls) == 3  # fourth leg is never submitted


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(side=1, signals=(False, True, False, False), legs=(2, 0))
    Cls.on_bar(stub, _stub_bar())
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.SELL, 100.0)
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
    assert stub._short_legs == 1 and stub._long_legs == 0


def test_ema_close_then_same_bar_entry_is_deferred():
    stub, calls, _ = _bar_stub(side=-1, signals=(False, True, False, True), legs=(0, 3))
    Cls.on_bar(stub, _stub_bar())
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.SELL, 100.0)


def test_stop_loss_closes_reduce_only_and_latches_until_flat():
    stub, calls, state = _bar_stub(side=1, legs=(1, 0))
    Cls.on_bar(stub, _stub_bar(low=90.01))
    assert calls == []
    Cls.on_bar(stub, _stub_bar(low=90.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    state.update(side=0, pending=True, signals=(True, False, False, False))
    Cls.on_bar(stub, _stub_bar())
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    Cls.on_bar(stub, _stub_bar())
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_restart_position_is_protected_by_stop_from_average_fill():
    # No leg counters or recorded state after a restart: the stop uses avg_px_open.
    stub, calls, _ = _bar_stub(side=-1, average=100.0, legs=(0, 0))
    Cls.on_bar(stub, _stub_bar(high=110.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True

import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.rbi_ma_cross_bracket_flip import RbiMaCrossBracketFlip, RbiMaCrossBracketFlipConfig


def _bar(o: float, h: float, l: float, c: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{o:.2f}"),
        high=Price.from_str(f"{h:.2f}"),
        low=Price.from_str(f"{l:.2f}"),
        close=Price.from_str(f"{c:.2f}"),
        volume=Quantity.from_int(1000),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = RbiMaCrossBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = RbiMaCrossBracketFlip(config)
        self.assertEqual(strategy.config.ma1_period, 5)

    def test_advance_synthetic_bars(self) -> None:
        config = RbiMaCrossBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = RbiMaCrossBracketFlip(config)
        for i in range(30):
            c = 60000.0 + i * 10.0
            o = c - 50.0 if i % 2 == 0 else c + 50.0
            strategy._advance(_bar(o, c + 100.0, c - 100.0, c, i), trade=False)
        self.assertIsNotNone(strategy._yn_ema)
        self.assertIsNotNone(strategy._sig_ema)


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

from algorover_backtest_core.discovery import resolve_strategy  # noqa: E402
from strategies.rbi_ma_cross_bracket_flip import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
Cls = strategy_module.RbiMaCrossBracketFlip
CfgCls = strategy_module.RbiMaCrossBracketFlipConfig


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
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=10.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=10.0))
    _event(capsys)
    fraction = _preset()["strategy"]["order_fraction"]
    assert one == pytest.approx(100000.0 * 1.0 * fraction / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(100000.0 * 2.0 * fraction / (100.0 * 2.0), abs=0.01)
    assert two > one
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "rbi-ma-cross-bracket-flip"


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


@pytest.mark.parametrize("overrides", [{"max_total_exposure_fraction": 0.2}, {"max_total_exposure_fraction": 1.2}, {"stop_loss_pct": 100.0}, {"stop_loss_pct": 0.001}])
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
    notional = strategy.config.initial_capital * strategy.config.leverage * strategy.config.order_fraction
    assert notional == pytest.approx(30000.0)  # legacy notional_fraction 0.3 of 100000
    assert notional >= 5.0  # venue minimum notional
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ("stop_loss_pct",):
        assert definitions[name]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


def test_discovery_resolves_v3_package():
    descriptor = resolve_strategy("rbi_ma_cross_bracket_flip", strategies_root=Path(__file__).resolve().parents[2])
    assert descriptor.strategy_cls is Cls
    assert descriptor.config_cls is CfgCls


def _flip_stub(*, long=False, short=False, pending=False, positions=None, signals=(False, False)):
    calls = []
    st = {"flat": not (long or short), "pending": pending, "positions": positions or []}
    cfg = {**_preset()["strategy"], "instrument_id": INSTRUMENT}
    stub = SimpleNamespace(
        id="S-1", config=SimpleNamespace(**cfg), instrument=object(), signal_bar_type="BT",
        _exit_pending=False, _deferred_entry=None, _entry=0.0,
        _advance=lambda bar, trade: (signals[0], signals[1], 0.0, 0.0),
        portfolio=SimpleNamespace(is_flat=lambda i: st["flat"], is_net_long=lambda i: long,
                                  is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: st["positions"]),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_entry_order=lambda side, price: calls.append(("enter", side, price)) or True,
    )
    stub._has_pending = lambda: st["pending"]
    for name in ("_latch_exit", "_average_entry", "on_position_closed", "_reverse"):
        setattr(stub, name, MethodType(getattr(Cls, name), stub))
    return stub, calls, st


def _sbar(close):
    return SimpleNamespace(bar_type="BT", close=SimpleNamespace(as_double=lambda: close))


def test_flat_signal_enters_and_pending_blocks():
    stub, calls, _ = _flip_stub(signals=(True, False))
    Cls.on_bar(stub, _sbar(100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]
    stub, calls, _ = _flip_stub(signals=(False, True), pending=True)
    Cls.on_bar(stub, _sbar(100.0))
    assert calls == []


def test_existing_stop_closes_reduce_only_from_average_entry():
    pos = [SimpleNamespace(avg_px_open=100.0)]
    stub, calls, _ = _flip_stub(long=True, positions=pos)
    Cls.on_bar(stub, _sbar(99.5))
    assert calls == [("close", INSTRUMENT, True)] and stub._deferred_entry is None
    stub, calls, _ = _flip_stub(long=True, positions=pos)
    Cls.on_bar(stub, _sbar(99.51))
    assert calls == []
    stub, calls, _ = _flip_stub(short=True, positions=pos)
    Cls.on_bar(stub, _sbar(100.5))
    assert calls == [("close", INSTRUMENT, True)]


def test_reversal_closes_first_and_defers_the_new_side():
    stub, calls, _ = _flip_stub(long=True, positions=[SimpleNamespace(avg_px_open=100.0)], signals=(False, True))
    Cls.on_bar(stub, _sbar(100.05))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.SELL, 100.05)


def test_deferred_reversal_opens_only_when_flat_with_nothing_pending():
    event = SimpleNamespace(instrument_id=INSTRUMENT)
    stub, calls, st = _flip_stub(long=True)
    stub._deferred_entry = (OrderSide.SELL, 100.0)
    stub.on_position_closed(event)
    assert calls == [] and stub._deferred_entry is None
    st.update(flat=True, pending=True)
    stub._deferred_entry = (OrderSide.SELL, 100.0)
    stub.on_position_closed(event)
    assert calls == []
    st["pending"] = False
    stub._deferred_entry = (OrderSide.SELL, 100.0)
    stub.on_position_closed(event)
    assert calls == [("enter", OrderSide.SELL, 100.0)]


def test_restart_position_without_average_entry_latches_close():
    stub, calls, st = _flip_stub(long=True, positions=[], signals=(True, False))
    Cls.on_bar(stub, _sbar(100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    st.update(flat=True)
    stub.portfolio.is_net_long = lambda i: False
    Cls.on_bar(stub, _sbar(100.0))
    assert stub._exit_pending is False
    assert not [c for c in calls if c[0] == "enter"]

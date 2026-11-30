import json
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy as _resolve_strategy
from strategies.psar_ema_quantitative import PsarEmaQuantitative
from strategies.psar_ema_quantitative import PsarEmaQuantitativeConfig
from strategies.psar_ema_quantitative.strategy import _Ema, _SignalState


def resolve_strategy(name: str):
    return _resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])


class PackageTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = PsarEmaQuantitativeConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            ema_period=30,
            sar_start=0.02,
            sar_increment=0.02,
            sar_max=0.2,
            take_profit_fraction=0.32,
            stop_loss_fraction=0.16,
            session_start="09:15",
            session_end="15:15",
            warmup_days=2,
        )
        strategy = PsarEmaQuantitative(config)
        self.assertEqual(strategy.config.ema_period, 30)
        self.assertEqual(strategy.config.take_profit_fraction, 0.32)

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        values = preset["strategy"]
        config = PsarEmaQuantitativeConfig(
            **{
                **values,
                "instrument_id": InstrumentId.from_str(values["instrument_id"]),
                "bar_type": BarType.from_str(values["bar_type"]),
            },
        )
        self.assertEqual(config.instrument_id, config.bar_type.instrument_id)
        self.assertGreater(config.warmup_days, 0)
        self.assertLess(config.stop_loss_fraction, 1.0)

    def test_discovery_resolves_package(self):
        descriptor = resolve_strategy("psar_ema_quantitative")
        self.assertIs(descriptor.config_cls, PsarEmaQuantitativeConfig)
        self.assertIs(descriptor.strategy_cls, PsarEmaQuantitative)

    def test_ema_uses_first_value_seed(self):
        ema = _Ema(3)
        self.assertEqual(ema.update(10.0), 10.0)
        self.assertEqual(ema.update(14.0), 12.0)

    def test_signal_state_preserves_long_breakdown_direction(self):
        state = _SignalState()
        state.update(open_=11.0, high=12.5, low=10.5, close=12.0, psar=11.0, ema=10.0)
        state.update(open_=10.0, high=11.5, low=9.0, close=11.0, psar=9.5, ema=10.0)
        signal = state.update(open_=10.0, high=10.2, low=8.5, close=8.8, psar=9.0, ema=9.8)
        self.assertTrue(signal.long_entry)
        self.assertFalse(signal.short_entry)

    def test_session_uses_hourly_bar_open_time(self):
        strategy = PsarEmaQuantitative(
            PsarEmaQuantitativeConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            ),
        )
        event = datetime(2026, 8, 20, 11, 0, tzinfo=timezone.utc).timestamp()
        self.assertTrue(strategy._in_session(SimpleNamespace(ts_event=int(event * 1_000_000_000))))
        event = datetime(2026, 8, 20, 10, 0, tzinfo=timezone.utc).timestamp()
        self.assertFalse(strategy._in_session(SimpleNamespace(ts_event=int(event * 1_000_000_000))))


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _v3_ast
import json as _v3_json
from pathlib import Path as _V3Path
from types import MethodType as _V3MethodType
from types import SimpleNamespace as _V3NS
from unittest.mock import patch as _v3_patch

import pytest as _v3_pytest
from nautilus_trader.model.data import BarType as _V3BarType
from nautilus_trader.model.enums import OrderSide as _V3Side
from nautilus_trader.model.identifiers import InstrumentId as _V3InstrumentId

from strategies.psar_ema_quantitative import strategy as _v3_module
from strategies.psar_ema_quantitative.strategy import PsarEmaQuantitative as _V3Strategy
from strategies.psar_ema_quantitative.strategy import PsarEmaQuantitativeConfig as _V3Config

_V3_PACKAGE = _V3Path(__file__).resolve().parents[1]
_V3_INSTRUMENT = "INSTR-PERP.BINANCE"


def _v3_preset() -> dict:
    return _v3_json.loads((_V3_PACKAGE / "configs/default.json").read_text())


def _v3_manifest() -> dict:
    return _v3_json.loads((_V3_PACKAGE / "marketplace.json").read_text())


def _v3_sizing_stub(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    return _V3NS(
        config=_V3NS(**cfg), portfolio=object(), cache=object(),
        instrument=_V3NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                         make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _v3_size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _V3NS(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with _v3_patch.object(_v3_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _V3Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _v3_event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _v3_json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _v3_size(_v3_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _v3_event(capsys)
    two = _v3_size(_v3_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _v3_event(capsys)
    cfg = _v3_preset()["strategy"]
    assert float(one) == _v3_pytest.approx(
        cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert float(two) == _v3_pytest.approx(2 * float(one), abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "psar-ema-quantitative"


@_v3_pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
    stub = _v3_sizing_stub()
    cfg = stub.config
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    if kind == "position":
        kwargs = {"gross": cap}
    elif kind == "reservation":
        kwargs = {"reserved": cap}
    assert _v3_size(stub, **kwargs) is None
    event = _v3_event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _v3_ast.parse((_V3_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _v3_ast.walk(tree) if isinstance(n, _v3_ast.Call)
             and isinstance(n.func, _v3_ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _v3_ast.walk(tree) if isinstance(n, _v3_ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _v3_config(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _V3InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _V3BarType.from_str(cfg["bar_type"])
    return _V3Config(**cfg)


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _v3_preset()
    strategy = _V3Strategy(_v3_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = _v3_manifest()
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == _v3_pytest.approx(0.639393)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for field in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[field]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for field, definition in definitions.items():
        if "stop" in field and field.endswith("pct"):
            assert definition["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


def _v3_market_bar(high, low, close, open_=None, bar_type=None):
    return _V3NS(bar_type=bar_type, high=_V3NS(as_double=lambda: high),
                 low=_V3NS(as_double=lambda: low), close=_V3NS(as_double=lambda: close),
                 open=_V3NS(as_double=lambda: close if open_ is None else open_))

from nautilus_trader.model.enums import PositionSide as _V3PositionSide


def _v3_stub(*, flat=True, pending=False, positions=None, orders=None, entry_ids=(), exit_ids=(),
             signal=(False, False)):
    calls = []
    state = {"flat": flat, "pending": pending, "orders": orders or {}, "positions": positions or []}
    cfg = _v3_preset()["strategy"]
    stub = _V3NS(
        id="S-1", signal_bar_type="BAR", instrument=_V3NS(make_price=lambda value: round(value, 2)),
        config=_V3NS(**{**cfg, "instrument_id": _V3_INSTRUMENT}),
        portfolio=_V3NS(is_flat=lambda i: state["flat"]),
        cache=_V3NS(order=lambda cid: state["orders"].get(cid),
                    positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _entry_order_ids=set(entry_ids), _exit_order_ids=set(exit_ids),
        _advance=lambda bar: _V3NS(long_entry=signal[0], short_entry=signal[1]),
        _in_session=lambda bar: True,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_entry=lambda side, price: calls.append(("enter", side, price)),
        _submit_exits=lambda side, price, qty: calls.append(("exits", side, price, qty)),
    )
    for name in ("_is_live", "_ensure_exits", "_latch_exit"):
        setattr(stub, name, _V3MethodType(getattr(_V3Strategy, name), stub))
    return stub, calls, state


def _v3_bar(close=100.0):
    return _v3_market_bar(close + 1, close - 1, close, bar_type="BAR")


def test_v3_flat_signal_enters_through_sizing_path():
    stub, calls, _ = _v3_stub(signal=(True, False))
    _V3Strategy.on_bar(stub, _v3_bar(100.0))
    assert calls == [("enter", _V3Side.BUY, 100.0)]


def test_v3_live_exit_orders_leave_position_alone():
    stub, calls, _ = _v3_stub(flat=False, exit_ids={"T", "S"},
                              orders={"T": _V3NS(is_closed=False), "S": _V3NS(is_closed=False)},
                              signal=(True, False))
    _V3Strategy.on_bar(stub, _v3_bar())
    assert calls == []


def test_v3_restart_rebuilds_exits_from_avg_px_open_and_actual_quantity():
    position = _V3NS(avg_px_open=100.0, side=_V3PositionSide.SHORT, quantity=0.7)
    stub, calls, _ = _v3_stub(flat=False, positions=[position])
    _V3Strategy.on_bar(stub, _v3_bar())
    assert calls == [("exits", _V3Side.SELL, 100.0, 0.7)]


def test_v3_restart_without_strategy_record_latch_closes():
    stub, calls, state = _v3_stub(flat=False, signal=(True, False))
    _V3Strategy.on_bar(stub, _v3_bar())
    assert calls == [("cancel", _V3_INSTRUMENT), ("close", _V3_INSTRUMENT, True)]
    assert stub._exit_pending is True
    state["flat"] = True
    state["pending"] = True
    _V3Strategy.on_bar(stub, _v3_bar())
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _V3Strategy.on_bar(stub, _v3_bar())
    assert stub._exit_pending is False and calls[-1] == ("enter", _V3Side.BUY, 100.0)


def test_v3_exits_are_reduce_only_and_sized_from_actual_fill():
    captured = []
    stub = _V3NS(
        instrument=_V3NS(make_price=lambda value: round(value, 2)),
        config=_V3NS(**{**_v3_preset()["strategy"], "instrument_id": _V3_INSTRUMENT}),
        order_factory=_V3NS(
            limit=lambda **kw: _V3NS(client_order_id="T", **kw),
            stop_market=lambda **kw: _V3NS(client_order_id="S", **kw),
            create_list=lambda orders: orders),
        _exit_order_ids=set(), submit_order_list=lambda orders: captured.extend(orders),
    )
    _V3Strategy._submit_exits(stub, _V3Side.BUY, 100.0, 0.42)
    assert all(order.reduce_only and order.quantity == 0.42 for order in captured)
    cfg = _v3_preset()["strategy"]
    assert captured[1].trigger_price == _v3_pytest.approx(100.0 * (1 - cfg["stop_loss_fraction"]))


def test_v3_entry_fill_waits_for_complete_order_then_places_exits():
    calls = []
    orders = {"E": _V3NS(is_closed=False, filled_qty=0.3, avg_px=100.0)}
    stub = _V3NS(cache=_V3NS(order=lambda cid: orders[cid]), _entry_order_ids={"E"}, _exit_order_ids=set(),
                 _submit_exits=lambda side, price, qty: calls.append((side, price, qty)))
    event = _V3NS(client_order_id="E", order_side=_V3Side.BUY, last_px=_V3NS(as_double=lambda: 100.0),
                  last_qty=0.3)
    _V3Strategy.on_order_filled(stub, event)
    assert calls == []
    orders["E"] = _V3NS(is_closed=True, filled_qty=0.6, avg_px=100.5)
    _V3Strategy.on_order_filled(stub, event)
    assert calls == [(_V3Side.BUY, 100.5, 0.6)] and stub._entry_order_ids == set()


def test_v3_denied_or_rejected_entry_releases_tracking():
    stub = _V3NS(_entry_order_ids={"E"}, _exit_order_ids=set())
    stub._release = _V3MethodType(_V3Strategy._release, stub)
    _V3Strategy.on_order_denied(stub, _V3NS(client_order_id="E"))
    assert stub._entry_order_ids == set()


def test_v3_legacy_fixed_btc_order_maps_to_median_price_fraction():
    cfg = _v3_preset()["strategy"]
    # Legacy 1 BTC at the 2026-05-22..2026-08-20 median daily close 63939.3 USDT.
    assert cfg["initial_capital"] * cfg["leverage"] * cfg["order_fraction"] == _v3_pytest.approx(63939.3)
    assert "trade_size" not in cfg


@_v3_pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.8},
    {"max_total_exposure_fraction": 1.2},
    {"stop_loss_fraction": 0.0005},
])
def test_v3_invalid_config_rejected(overrides):
    with _v3_pytest.raises(ValueError):
        _V3Strategy(_v3_config(**overrides))


if __name__ == "__main__":
    unittest.main()

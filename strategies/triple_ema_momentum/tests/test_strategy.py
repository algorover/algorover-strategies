import json
import unittest
from datetime import UTC
from datetime import datetime
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.discovery import resolve_strategy as _core_resolve_strategy
from strategies.triple_ema_momentum import TripleEmaMomentum
from strategies.triple_ema_momentum import TripleEmaMomentumConfig
from strategies.triple_ema_momentum.strategy import double_ema_value
from strategies.triple_ema_momentum.strategy import protective_prices
from strategies.triple_ema_momentum.strategy import session_permissions
from strategies.triple_ema_momentum.strategy import triple_cross_direction


def resolve_strategy(name: str):
    return _core_resolve_strategy(name, strategies_root=Path(__file__).resolve().parents[2])


class TripleEmaMomentumTest(unittest.TestCase):
    def test_package_exports_exactly_one_strategy_pair(self) -> None:
        self.assertTrue(issubclass(TripleEmaMomentumConfig, StrategyConfig))
        self.assertTrue(issubclass(TripleEmaMomentum, Strategy))
        self.assertEqual(
            __import__("strategies.triple_ema_momentum", fromlist=["__all__"]).__all__,
            ["TripleEmaMomentum", "TripleEmaMomentumConfig"],
        )

    def test_source_defaults_are_preserved_by_explicit_config(self) -> None:
        config = TripleEmaMomentumConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL"
            ),
        )
        self.assertEqual(
            (
                config.fast_period,
                config.standard_period,
                config.slow_period,
                config.take_profit_ticks,
                config.stop_loss_ticks,
                config.trade_london,
                config.trade_new_york,
                config.risk_percent,
            ),
            (25, 50, 100, 50, 100, True, True, 1.0),
        )

    def test_default_preset_is_loadable_and_internally_consistent(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(config_path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        market = preset["backtest"]["markets"][0]
        self.assertEqual(strategy["instrument_id"], market["instrument_id"])
        self.assertEqual(strategy["bar_type"], market["bar_type"])
        self.assertTrue(strategy["fast_period"] < strategy["standard_period"])
        self.assertTrue(strategy["standard_period"] < strategy["slow_period"])
        TripleEmaMomentumConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            **{
                key: value
                for key, value in strategy.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )

    def test_double_ema_and_simultaneous_cross_direction(self) -> None:
        self.assertEqual(double_ema_value(12.0, 10.0), 14.0)
        self.assertEqual(triple_cross_direction(9, 10, 11, 12, 11, 11.5), 1)
        self.assertEqual(triple_cross_direction(12, 11, 10, 9, 10, 9.5), -1)
        self.assertEqual(triple_cross_direction(9, 10, 11, 10.5, 10, 11.5), 0)
        self.assertEqual(triple_cross_direction(10, 10, 10, 10, 9, 8), 1)

    def test_sessions_use_source_utc_windows_and_flags(self) -> None:
        self.assertEqual(
            session_permissions(datetime(2026, 8, 19, 3, tzinfo=UTC), True, True),
            (True, False),
        )
        self.assertEqual(
            session_permissions(datetime(2026, 8, 19, 8, tzinfo=UTC), True, True),
            (True, True),
        )
        self.assertEqual(
            session_permissions(datetime(2026, 8, 19, 11, tzinfo=UTC), True, True),
            (False, True),
        )
        self.assertEqual(
            session_permissions(datetime(2026, 8, 19, 16, tzinfo=UTC), True, True),
            (False, False),
        )
        self.assertEqual(
            session_permissions(datetime(2026, 8, 19, 9, tzinfo=UTC), False, True),
            (False, True),
        )

    def test_protective_prices_preserve_tick_offsets(self) -> None:
        self.assertEqual(protective_prices(100.0, 0.1, 1, 50, 100), (105.0, 90.0))
        self.assertEqual(protective_prices(100.0, 0.1, -1, 50, 100), (95.0, 110.0))

    def test_local_discovery_resolves_strategy(self) -> None:
        resolved = resolve_strategy("triple_ema_momentum")
        self.assertIs(resolved.strategy_cls, TripleEmaMomentum)
        self.assertIs(resolved.config_cls, TripleEmaMomentumConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.triple_ema_momentum import strategy as _module
from strategies.triple_ema_momentum.strategy import TripleEmaMomentum as _Strategy
from strategies.triple_ema_momentum.strategy import TripleEmaMomentumConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]


def _v3_preset(name: str = "default") -> dict:
    return _json.loads((_PACKAGE / f"configs/{name}.json").read_text())


def _v3_config(**overrides):
    from nautilus_trader.model.data import BarType
    from nautilus_trader.model.identifiers import InstrumentId

    cfg = {**_v3_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


def _sizing_stub(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(current_equity=equity or stub.config.initial_capital,
                   current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "triple-ema-momentum"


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
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


@pytest.mark.parametrize("overrides", [
    {'order_fraction': 0.5},
    {'max_total_exposure_fraction': 1.5},
    {'leverage': 0.5},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _v3_preset()
    strategy = _Strategy(_v3_config())
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_ticks"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- protection rebuild, reversal and latch behaviour ------------------------------

from datetime import datetime as _dt
from datetime import timezone as _tz
from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_TS = int(_dt(2026, 7, 1, 9, 15, tzinfo=_tz.utc).timestamp() * 1_000_000_000)


def _mbar(close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(close + 0.5), low=f(close - 0.5), close=f(close),
               open=f(close), volume=f(1.0), ts_event=_TS)


class _Order(_NS):
    pass


def _stub(*, net=0.0, pending=False, record=True, direction=0):
    calls = []
    live = {"net": net, "pending": pending,
            "positions": [_NS(avg_px_open=100.0, quantity=3.0, is_long=net > 0)] if net and record else []}
    cfg = _v3_config()

    def _factory(kind):
        return lambda **kw: _Order(kind=kind, side=kw["order_side"], quantity=kw["quantity"],
                                   px=kw.get("trigger_price", kw.get("price")),
                                   reduce_only=kw.get("reduce_only", False), client_order_id=kind)

    stub = _NS(
        id="S-1", signal_bar_type="BT",
        instrument=_NS(make_price=lambda p: round(p, 4), price_increment=_NS(as_double=lambda: 0.01)),
        config=_NS(**{k: getattr(cfg, k) for k in cfg.__struct_fields__}),
        portfolio=_NS(is_net_long=lambda i: live["net"] > 0, is_net_short=lambda i: live["net"] < 0),
        cache=_NS(positions_open=lambda **kw: live["positions"],
                  orders_open=lambda **kw: [1] if live["pending"] else [],
                  orders_inflight=lambda **kw: []),
        _exit_pending=False, _deferred_entry=None, _pending_direction=None,
        _entry_order_ids=set(), _exit_order_ids=set(), _previous_demas=(1.0, 1.0, 1.0),
        direction=direction,
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _qty=lambda price: 2.0,
        submit_order=lambda o: calls.append((o.kind, o.side, o.quantity, o.px, o.reduce_only)),
        order_factory=_NS(market=_factory("market"), stop_market=_factory("stop"), limit=_factory("limit")),
    )
    stub._update_demas = lambda close: (2.0, 2.0, 2.0)
    for name in ("_latch_exit", "_is_flat", "_has_pending", "_open", "_position_record",
                 "_rebuild_protection", "_submit_protection", "on_position_closed"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def _with_direction(value):
    return _patch.object(_module, "triple_cross_direction", return_value=value)


def test_flat_signal_opens_sized_entry():
    stub, calls, _ = _stub()
    with _with_direction(1):
        _Strategy.on_bar(stub, _mbar())
    assert calls == [("market", _Side.BUY, 2.0, None, False)] and stub._pending_direction == 1


def test_restart_rebuilds_reduce_only_exits_from_avg_px_open():
    stub, calls, _ = _stub(net=3.0)
    with _with_direction(0):
        _Strategy.on_bar(stub, _mbar())
    assert calls == [("limit", _Side.SELL, 3.0, 100.5, True), ("stop", _Side.SELL, 3.0, 99.0, True)]


def test_short_rebuild_uses_buy_side_exits():
    stub, calls, _ = _stub(net=-3.0)
    with _with_direction(0):
        _Strategy.on_bar(stub, _mbar())
    assert calls == [("limit", _Side.BUY, 3.0, 99.5, True), ("stop", _Side.BUY, 3.0, 101.0, True)]


def test_position_without_record_latches_reduce_only_close_until_flat():
    stub, calls, live = _stub(net=3.0, record=False)
    with _with_direction(0):
        _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    live.update(net=0.0, pending=True)
    with _with_direction(1):
        _Strategy.on_bar(stub, _mbar())
    assert stub._exit_pending and not [c for c in calls if c[0] == "market"]
    live["pending"] = False
    with _with_direction(1):
        _Strategy.on_bar(stub, _mbar())
    assert not stub._exit_pending and calls[-1][0] == "market"


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, live = _stub(net=-3.0, pending=True)
    with _with_direction(1):
        _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)]
    assert stub._deferred_entry == (1, 100.0)
    closed = _NS(instrument_id=stub.config.instrument_id)
    _Strategy.on_position_closed(stub, closed)  # still short -> no entry
    assert not [c for c in calls if c[0] == "market"]
    stub._deferred_entry = (1, 100.0)
    live.update(net=0.0, positions=[])
    _Strategy.on_position_closed(stub, closed)  # exits still working -> no entry
    assert not [c for c in calls if c[0] == "market"]
    live["pending"] = False
    stub._deferred_entry = (1, 100.0)
    _Strategy.on_position_closed(stub, closed)
    assert calls[-1] == ("market", _Side.BUY, 2.0, None, False)


def test_same_side_signal_does_not_add():
    stub, calls, _ = _stub(net=3.0, pending=True)
    with _with_direction(1):
        _Strategy.on_bar(stub, _mbar())
    assert calls == []


def test_working_entry_blocks_new_signal():
    stub, calls, _ = _stub(pending=True)
    stub._pending_direction = -1
    with _with_direction(1):
        _Strategy.on_bar(stub, _mbar())
    assert calls == []


if __name__ == "__main__":
    unittest.main()

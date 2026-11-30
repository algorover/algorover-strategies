import json
import unittest
from pathlib import Path

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.trading.strategy import Strategy

from strategies.triple_ema_crossover_smart_r2r import TripleEmaCrossoverSmartR2R
from strategies.triple_ema_crossover_smart_r2r import TripleEmaCrossoverSmartR2RConfig
from strategies.triple_ema_crossover_smart_r2r.strategy import break_even_trigger_price
from strategies.triple_ema_crossover_smart_r2r.strategy import crossover_signal
from strategies.triple_ema_crossover_smart_r2r.strategy import protective_prices


class TripleEmaCrossoverSmartR2RTest(unittest.TestCase):
    def test_package_exports_exactly_one_strategy_pair(self) -> None:
        self.assertTrue(issubclass(TripleEmaCrossoverSmartR2RConfig, StrategyConfig))
        self.assertTrue(issubclass(TripleEmaCrossoverSmartR2R, Strategy))

    def test_source_defaults_with_explicit_config(self) -> None:
        config = TripleEmaCrossoverSmartR2RConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"
            ),
        )
        self.assertEqual(config.fast_ema_period, 8)
        self.assertEqual(config.medium_ema_period, 21)
        self.assertEqual(config.slow_ema_period, 89)
        self.assertEqual(config.fixed_risk_reward, 1.0)
        self.assertEqual(config.stop_loss_percentage, 0.001)
        self.assertEqual(config.take_profit_percentage, 0.0025)

    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        config_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(config_path.read_text(encoding="utf-8"))
        strategy = preset["strategy"]
        market = preset["backtest"]["markets"][0]
        self.assertEqual(strategy["instrument_id"], market["instrument_id"])
        self.assertEqual(strategy["bar_type"], market["bar_type"])
        self.assertGreater(strategy["warmup_days"], 0)
        self.assertLess(strategy["fast_ema_period"], strategy["medium_ema_period"])
        self.assertLess(strategy["medium_ema_period"], strategy["slow_ema_period"])
        TripleEmaCrossoverSmartR2RConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            fast_ema_period=strategy["fast_ema_period"],
            medium_ema_period=strategy["medium_ema_period"],
            slow_ema_period=strategy["slow_ema_period"],
            fixed_risk_reward=strategy["fixed_risk_reward"],
            stop_loss_percentage=strategy["stop_loss_percentage"],
            take_profit_percentage=strategy["take_profit_percentage"],
            warmup_days=strategy["warmup_days"],
        )

    def test_long_signal_requires_cross_trend_and_bullish_bar(self) -> None:
        self.assertEqual(crossover_signal(9, 10, 11, 10, 9, 10, 12), 1)
        self.assertEqual(crossover_signal(9, 10, 11, 10, 13, 10, 12), 0)
        self.assertEqual(crossover_signal(9, 10, 11, 10, 9, 12, 12), 0)
        self.assertEqual(crossover_signal(11, 10, 12, 10, 9, 10, 12), 0)

    def test_short_signal_requires_cross_trend_and_bearish_bar(self) -> None:
        self.assertEqual(crossover_signal(11, 10, 9, 10, 11, 12, 8), -1)
        self.assertEqual(crossover_signal(11, 10, 9, 10, 7, 12, 8), 0)
        self.assertEqual(crossover_signal(11, 10, 9, 10, 11, 8, 8), 0)
        self.assertEqual(crossover_signal(9, 10, 8, 10, 11, 12, 8), 0)

    def test_protective_prices_preserve_long_and_short_direction(self) -> None:
        self.assertEqual(protective_prices(1, 100.0, 0.001, 0.0025), (99.9, 100.25))
        self.assertEqual(protective_prices(-1, 100.0, 0.001, 0.0025), (100.1, 99.75))
        with self.assertRaisesRegex(ValueError, "Direction must be either 1 or -1"):
            protective_prices(0, 100.0, 0.001, 0.0025)

    def test_break_even_trigger_uses_entry_risk_multiple(self) -> None:
        self.assertAlmostEqual(break_even_trigger_price(100.0, 0.001, 1.0), 100.1)
        self.assertAlmostEqual(break_even_trigger_price(100.0, 0.001, 2.0), 100.2)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.triple_ema_crossover_smart_r2r import strategy as _module
from strategies.triple_ema_crossover_smart_r2r.strategy import TripleEmaCrossoverSmartR2R as _Strategy
from strategies.triple_ema_crossover_smart_r2r.strategy import TripleEmaCrossoverSmartR2RConfig as _Config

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
    assert event["strategy_slug"] == "triple-ema-crossover-smart-r2r"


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
    {'stop_loss_percentage': 5e-05},
    {'stop_loss_percentage': 1.0},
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
    assert definitions["stop_loss_percentage"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- protection rebuild, reversal and latch behaviour ------------------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTR = "X-PERP.BINANCE"


def _mbar(close=100.0, high=None):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high or close + 0.05), low=f(close - 0.05), close=f(close),
               open=f(close), volume=f(1.0), ts_event=10**18)


class _Order(_NS):
    pass


def _stub(*, net=0.0, pending=False, inflight=False, record=True, direction=0):
    calls = []
    live = {"net": net, "pending": pending, "inflight": inflight,
            "positions": [_NS(avg_px_open=100.0, quantity=3.0)] if net and record else []}
    cfg = _v3_config()

    def _factory(kind):
        return lambda **kw: _Order(kind=kind, side=kw["order_side"], quantity=kw["quantity"],
                                   px=kw.get("trigger_price", kw.get("price")),
                                   reduce_only=kw.get("reduce_only", False), client_order_id=kind,
                                   is_closed=False)

    stub = _NS(
        id="S-1", signal_bar_type="BT", instrument=_NS(make_price=lambda p: round(p, 4)),
        config=_NS(**{k: getattr(cfg, k) for k in cfg.__struct_fields__}),
        portfolio=_NS(is_net_long=lambda i: live["net"] > 0, is_net_short=lambda i: live["net"] < 0,
                      net_position=lambda i: live["net"]),
        cache=_NS(positions_open=lambda **kw: live["positions"],
                  orders_open=lambda **kw: [1] if live["pending"] else [],
                  orders_inflight=lambda **kw: [1] if live["inflight"] else []),
        _exit_pending=False, _deferred_entry=None, entry_order=None, stop_order=None, target_order=None,
        pending_direction=0, pending_stop_price=0.0, pending_target_price=0.0, entry_price=0.0,
        break_even_active=False, direction=direction,
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        cancel_order=lambda o: calls.append(("cancel_order", o.kind)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _qty=lambda price: 2.0,
        submit_order=lambda o: calls.append((o.kind, o.side, o.quantity, o.px, o.reduce_only)),
        order_factory=_NS(market=_factory("market"), stop_market=_factory("stop"), limit=_factory("limit")),
    )
    stub._advance = lambda bar: stub.direction
    for name in ("_latch_exit", "_is_flat", "_has_pending", "_has_pending_orders", "_submit_entry", "_open",
                 "_submit_protective_orders", "_position_record", "_rebuild_protection",
                 "_cancel_protective_orders", "_move_long_stop_to_break_even", "on_position_closed"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def test_flat_signal_opens_sized_entry():
    stub, calls, _ = _stub(direction=1)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("market", _Side.BUY, 2.0, None, False)]
    assert stub.pending_stop_price == pytest.approx(99.9)


def test_restart_rebuilds_reduce_only_exits_from_avg_px_open():
    stub, calls, _ = _stub(net=3.0)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("stop", _Side.SELL, 3.0, 99.9, True), ("limit", _Side.SELL, 3.0, 100.25, True)]


def test_short_rebuild_uses_buy_side_exits():
    stub, calls, _ = _stub(net=-3.0)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("stop", _Side.BUY, 3.0, 100.1, True), ("limit", _Side.BUY, 3.0, 99.75, True)]


def test_position_without_record_latches_reduce_only_close_until_flat():
    stub, calls, live = _stub(net=3.0, record=False)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    live.update(net=0.0, pending=True)
    stub.direction = 1
    _Strategy.on_bar(stub, _mbar())
    assert stub._exit_pending and not [c for c in calls if c[0] == "market"]
    live["pending"] = False
    _Strategy.on_bar(stub, _mbar())
    assert not stub._exit_pending and calls[-1][0] == "market"


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, live = _stub(net=-3.0, pending=True, direction=1)
    stub.stop_order = _Order(kind="stop", is_closed=False)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel_order", "stop"), ("close", True)]
    assert stub._deferred_entry == (1, 100.0)
    _Strategy.on_position_closed(stub, _NS(instrument_id=stub.config.instrument_id))  # still short -> no entry
    assert not [c for c in calls if c[0] == "market"]
    stub._deferred_entry = (1, 100.0)
    live.update(net=0.0, positions=[])
    _Strategy.on_position_closed(stub, _NS(instrument_id=stub.config.instrument_id))  # exits still working -> no entry
    assert not [c for c in calls if c[0] == "market"]
    live["pending"] = False
    stub._deferred_entry = (1, 100.0)
    _Strategy.on_position_closed(stub, _NS(instrument_id=stub.config.instrument_id))
    assert calls[-1] == ("market", _Side.BUY, 2.0, None, False)


def test_same_side_signal_does_not_add():
    stub, calls, _ = _stub(net=3.0, pending=True, direction=1)
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


def test_inflight_order_blocks_entry():
    stub, calls, _ = _stub(inflight=True, direction=1)
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


def test_break_even_moves_long_stop_with_position_quantity():
    stub, calls, _ = _stub(net=3.0, pending=True)
    stub.pending_direction, stub.entry_price = 1, 100.0
    stub.stop_order = _Order(kind="stop", quantity=3.0, is_closed=False)
    _Strategy.on_bar(stub, _mbar(high=100.1))
    assert calls == [("cancel_order", "stop"), ("stop", _Side.SELL, 3.0, 100.0, True)]


if __name__ == "__main__":
    unittest.main()

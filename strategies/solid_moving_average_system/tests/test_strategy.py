import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.solid_moving_average_system import SolidMovingAverageSystem
from strategies.solid_moving_average_system import SolidMovingAverageSystemConfig
from strategies.solid_moving_average_system.strategy import _PineEma
from strategies.solid_moving_average_system.strategy import _PineSmma
from strategies.solid_moving_average_system.strategy import _aligned_signal
from strategies.solid_moving_average_system.strategy import _in_london_session


class SolidMovingAverageSystemTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = SolidMovingAverageSystemConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = SolidMovingAverageSystem(config)

        self.assertEqual(
            (
                strategy.config.smma_length_1,
                strategy.config.smma_length_2,
                strategy.config.smma_length_3,
                strategy.config.smma_length_4,
                strategy.config.ema_length,
            ),
            (3, 6, 9, 50, 200),
        )
        self.assertEqual(strategy.config.take_profit_ticks, 300)
        self.assertEqual(strategy.config.stop_loss_ticks, 300)
        self.assertEqual(strategy.config.risk_percent, 1.0)
        self.assertEqual(strategy.config.order_fraction, 0.0015)

    def test_smma_uses_sma_seed_and_recursive_updates(self):
        indicator = _PineSmma(3)

        self.assertIsNone(indicator.update(1.0))
        self.assertIsNone(indicator.update(2.0))
        self.assertEqual(indicator.update(3.0), 2.0)
        self.assertAlmostEqual(indicator.update(5.0), 3.0)

    def test_ema_uses_sma_seed(self):
        indicator = _PineEma(3)

        self.assertIsNone(indicator.update(1.0))
        self.assertIsNone(indicator.update(2.0))
        self.assertEqual(indicator.update(3.0), 2.0)
        self.assertEqual(indicator.update(4.0), 3.0)

    def test_alignment_preserves_both_signal_directions(self):
        self.assertEqual(_aligned_signal(6.0, 5.0, 4.0, 3.0, 2.0, 1.0), (True, False))
        self.assertEqual(_aligned_signal(1.0, 2.0, 3.0, 4.0, 5.0, 6.0), (False, True))
        self.assertEqual(_aligned_signal(6.0, 5.0, 5.0, 3.0, 2.0, 1.0), (False, False))

    def test_london_session_matches_source_boundaries(self):
        self.assertFalse(_in_london_session(179))
        self.assertTrue(_in_london_session(180))
        self.assertTrue(_in_london_session(644))
        self.assertFalse(_in_london_session(645))

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = dict(payload["strategy"])
        strategy_values["instrument_id"] = InstrumentId.from_str(strategy_values["instrument_id"])
        strategy_values["bar_type"] = BarType.from_str(strategy_values["bar_type"])

        config = SolidMovingAverageSystemConfig(**strategy_values)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(int(config.warmup_days) * 24, int(config.ema_length))


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from strategies.solid_moving_average_system import strategy as _module
from strategies.solid_moving_average_system.strategy import SolidMovingAverageSystem as _Strategy
from strategies.solid_moving_average_system.strategy import SolidMovingAverageSystemConfig as _Config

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
    assert event["strategy_slug"] == "solid-moving-average-system"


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
        assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    # Source sizing mapping.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.0015)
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


# --- reversal, bracket, stop backup, restart and latch behaviour ----------------------

from types import MethodType as _MethodType

from nautilus_trader.model.enums import OrderSide as _Side

_INSTR = "X-PERP.BINANCE"


def _mbar(high=101.0, low=99.0, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(close),
               volume=f(1.0), ts_event=10**18)


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False,
          signal=(False, False), session=True):
    calls = []
    live = {"long": long, "short": short, "pending": pending, "signal": signal,
            "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    stub = _NS(
        id="S-1", signal_bar_type="BT",
        instrument=_NS(price_increment=_NS(as_double=lambda: 0.01),
                       make_price=lambda v: _NS(as_double=lambda: round(v, 2))),
        config=_NS(instrument_id=_INSTR, bar_type="BT", stop_loss_ticks=300),
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"]),
        cache=_NS(positions_open=lambda **kw: live["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _entry_order_ids=set(), _exit_order_ids=set(),
        _advance=lambda bar: live["signal"],
        _bar_is_in_session=lambda bar: session,
        _has_pending=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _submit_entry=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_flatten"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def _flat(live):
    live.update(long=False, short=False, positions=[])


def test_flat_alignment_enters():
    stub, calls, _ = _stub(signal=(True, False))
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("enter", _Side.BUY, 100.0)]


def test_reversal_flattens_first_and_opens_only_when_flat():
    stub, calls, live = _stub(short=True, signal=(True, False))
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)]
    assert stub._deferred_entry == (_Side.BUY, 100.0)
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTR))  # still short -> no entry
    assert not [c for c in calls if c[0] == "enter"]
    _flat(live)
    stub._deferred_entry = (_Side.BUY, 100.0)
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTR))
    assert calls[-1] == ("enter", _Side.BUY, 100.0)


def test_resting_exits_block_new_entries():
    stub, calls, _ = _stub(long=True, pending=True, signal=(False, True))
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


def test_tick_stop_backup_from_avg_px_open_latches_reduce_only_close():
    stub, calls, live = _stub(long=True, avg=100.0)
    _Strategy.on_bar(stub, _mbar(low=97.01))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(low=97.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(live)
    live["pending"] = True
    live["signal"] = (True, False)
    _Strategy.on_bar(stub, _mbar())
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    live["pending"] = False
    _Strategy.on_bar(stub, _mbar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY, 100.0)


def test_short_tick_stop_boundary():
    stub, calls, _ = _stub(short=True, avg=100.0)
    _Strategy.on_bar(stub, _mbar(high=102.99))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=103.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _stub(long=True, record=False)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_out_of_session_flattens():
    stub, calls, _ = _stub(long=True, session=False, signal=(True, False))
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)]


def test_entry_fill_submits_reduce_only_exits_from_fill_quantity():
    submitted = []
    factory = _NS(
        limit=lambda **kw: _NS(client_order_id="TP", **kw),
        stop_market=lambda **kw: _NS(client_order_id="SL", **kw),
    )
    stub = _NS(
        config=_NS(instrument_id=_INSTR, take_profit_ticks=300, stop_loss_ticks=300),
        instrument=_NS(price_increment=_NS(as_double=lambda: 0.01), make_price=lambda v: round(v, 2)),
        order_factory=factory, submit_order=submitted.append,
        _entry_order_ids={"E"}, _exit_order_ids=set(),
    )
    stub._submit_exits = _MethodType(_Strategy._submit_exits, stub)
    _Strategy.on_order_filled(stub, _NS(client_order_id="E", order_side=_Side.BUY,
                                        last_px=_NS(as_double=lambda: 100.0), last_qty="Q"))
    assert [o.client_order_id for o in submitted] == ["TP", "SL"]
    assert all(o.reduce_only and o.quantity == "Q" and o.order_side == _Side.SELL for o in submitted)
    assert submitted[0].price == 103.0 and submitted[1].trigger_price == 97.0


def test_on_stop_cancels_and_closes_reduce_only():
    stub, calls, _ = _stub(long=True)
    stub.unsubscribe_bars = lambda bt: calls.append(("unsubscribe",))
    _Strategy.on_stop(stub)
    assert calls == [("cancel",), ("close", True), ("unsubscribe",)]


if __name__ == "__main__":
    unittest.main()

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.three_ema_trend_following_strategy import ThreeEmaTrendFollowingStrategy
from strategies.three_ema_trend_following_strategy import ThreeEmaTrendFollowingStrategyConfig
from strategies.three_ema_trend_following_strategy.strategy import _stop_price
from strategies.three_ema_trend_following_strategy.strategy import _trend_signals


class SignalTests(unittest.TestCase):
    def test_all_emas_must_rise_for_long_signal(self):
        self.assertEqual(_trend_signals((1.0, 2.0, 3.0), (2.0, 3.0, 4.0)), (True, False))
        self.assertEqual(_trend_signals((1.0, 2.0, 3.0), (2.0, 2.0, 4.0)), (False, False))

    def test_all_emas_must_fall_for_short_signal(self):
        self.assertEqual(_trend_signals((3.0, 2.0, 1.0), (2.0, 1.0, 0.5)), (False, True))
        self.assertEqual(_trend_signals((3.0, 2.0, 1.0), (2.0, 2.0, 0.5)), (False, False))

    def test_stop_prices_match_source_percentage_formula(self):
        self.assertAlmostEqual(_stop_price(100.0, 5.0, True), 95.0)
        self.assertAlmostEqual(_stop_price(100.0, 5.0, False), 105.0)


class PackageTests(unittest.TestCase):
    def test_source_defaults_construct_strategy(self):
        config = ThreeEmaTrendFollowingStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            ema1_period=10,
            ema2_period=20,
            ema3_period=30,
            long_only=False,
            stop_loss_pct=5.0,
            use_stop_loss=False,
        )
        strategy = ThreeEmaTrendFollowingStrategy(config)
        self.assertEqual(
            (
                strategy.config.ema1_period,
                strategy.config.ema2_period,
                strategy.config.ema3_period,
                strategy.config.long_only,
                strategy.config.stop_loss_pct,
                strategy.config.use_stop_loss,
            ),
            (10, 20, 30, False, 5.0, False),
        )

    def test_recommended_preset_is_loadable_and_consistent(self):
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(preset_path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = ThreeEmaTrendFollowingStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            **{
                key: value
                for key, value in strategy_data.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )
        strategy = ThreeEmaTrendFollowingStrategy(config)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertTrue(all(ema.initialized is False for ema in strategy._emas))


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.three_ema_trend_following_strategy import strategy as _module
from strategies.three_ema_trend_following_strategy.strategy import ThreeEmaTrendFollowingStrategy as _Strategy
from strategies.three_ema_trend_following_strategy.strategy import ThreeEmaTrendFollowingStrategyConfig as _Config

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
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "three-ema-trend-following-strategy"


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
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 26.0},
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
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant.get("venues", {}).values():
            assert venue.get("default_leverage", 1.0) == strategy.config.leverage
            assert venue["starting_balance"] == strategy.config.initial_capital
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is True
    # Source sizing mapping: fixed 1 HYPE x HYPEUSDT 1d median 61.133 (2026-05-22..2026-08-20) = 61.133 notional.
    assert strategy.config.leverage * strategy.config.order_fraction * strategy.config.initial_capital == \
        pytest.approx(100000 * 1 * 0.00061133)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert [d["name"] for d in manifest["parameter_definitions"]] == list(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert all(len(text) <= 256 for text in manifest["limitations"] + manifest["capabilities"])


# --- reversal, stop, restart and latch behaviour -----------------------------------

_INSTR = "X-PERP.BINANCE"
_PCT = _v3_preset()["strategy"]["stop_loss_pct"]
_NONE, _UP, _DOWN = (False, False), (True, False), (False, True)


def _mbar(high=101.0, low=99.0, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(close))


def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, opening=False, signal=_NONE,
          long_only=False):
    calls = []
    live = {"long": long, "short": short, "pending": pending, "opening": opening, "signal": signal,
            "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    stub = _NS(
        id="S-1", instrument=object(), signal_bar_type="BT", _previous=(1.0, 1.0, 1.0),
        config=_NS(instrument_id=_INSTR, bar_type="BT", stop_loss_pct=_PCT, long_only=long_only,
                   use_stop_loss=False),
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: live["short"]),
        cache=_NS(positions_open=lambda **kw: live["positions"]),
        _update=lambda bar: (2.0, 2.0, 2.0),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: live["pending"], _has_inflight_orders=lambda: False,
        _has_opening_order=lambda: live["opening"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _open=lambda side, price: calls.append(("open", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_set_position"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def _run(stub, live, bar):
    with _patch.object(_module, "_trend_signals", return_value=live["signal"]):
        _Strategy.on_bar(stub, bar)


def _flat(live):
    live.update(long=False, short=False, positions=[])


def _opens(calls):
    return [c for c in calls if c[0] == "open"]


def test_flat_signal_opens_through_sizing_path():
    stub, calls, live = _stub(signal=_UP)
    _run(stub, live, _mbar())
    assert _opens(calls) == [("open", _Side.BUY, 100.0)]


def test_lost_direction_closes_without_reentry():
    stub, calls, live = _stub(long=True, signal=_NONE)
    _run(stub, live, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._deferred_entry is None


def test_long_only_short_signal_only_exits():
    stub, calls, live = _stub(long=True, signal=_DOWN, long_only=True)
    _run(stub, live, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._deferred_entry is None


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, live = _stub(short=True, signal=_UP)
    _run(stub, live, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._deferred_entry == (_Side.BUY, 100.0)
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTR))  # still short -> no entry
    assert not _opens(calls)
    _flat(live)
    live["opening"] = True
    stub._deferred_entry = (_Side.BUY, 100.0)
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTR))  # opening order pending -> no entry
    assert not _opens(calls)
    live["opening"] = False
    stub._deferred_entry = (_Side.BUY, 100.0)
    _Strategy.on_position_closed(stub, _NS(instrument_id=_INSTR))
    assert _opens(calls) == [("open", _Side.BUY, 100.0)]


def test_long_stop_from_actual_fill_latches_reduce_only_close():
    stub, calls, live = _stub(long=True, signal=_UP)
    _run(stub, live, _mbar(low=100.0 - _PCT + 0.01))
    assert calls == []
    _run(stub, live, _mbar(low=100.0 - _PCT))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    _flat(live)
    live["pending"] = True
    _run(stub, live, _mbar())
    assert stub._exit_pending and not _opens(calls)
    live["pending"] = False
    live["signal"] = _NONE
    _run(stub, live, _mbar())
    assert not stub._exit_pending and not _opens(calls)


def test_short_stop_at_exact_boundary():
    stub, calls, live = _stub(short=True, signal=_DOWN)
    _run(stub, live, _mbar(high=100.0 + _PCT - 0.01))
    assert calls == []
    _run(stub, live, _mbar(high=100.0 + _PCT))
    assert calls == [("cancel",), ("close", True)]


def test_restart_rebuilds_stop_from_avg_px_open():
    stub, calls, live = _stub(long=True, avg=200.0, signal=_UP)
    _run(stub, live, _mbar(high=201.0, low=200.0 - 2 * _PCT + 0.5, close=199.0))
    assert calls == []
    _run(stub, live, _mbar(high=201.0, low=200.0 - 2 * _PCT, close=199.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, live = _stub(long=True, record=False, signal=_UP)
    _run(stub, live, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_on_stop_cancels_and_closes_reduce_only():
    stub, calls, _ = _stub(long=True)
    stub.unsubscribe_bars = lambda bt: calls.append(("unsubscribe",))
    _Strategy.on_stop(stub)
    assert calls == [("cancel",), ("close", True), ("unsubscribe",)]


if __name__ == "__main__":
    unittest.main()

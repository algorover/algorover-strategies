import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.vidya_trend_strategy import VidyaTrendStrategy
from strategies.vidya_trend_strategy import VidyaTrendStrategyConfig
from strategies.vidya_trend_strategy.strategy import _Vidya
from strategies.vidya_trend_strategy.strategy import _slope_signal


class VidyaTrendStrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = VidyaTrendStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            vidya_length=50,
            momentum_period=9,
            order_fraction=0.04,
            max_entries=25,
            warmup_days=5,
        )
        strategy = VidyaTrendStrategy(config)
        self.assertEqual(strategy.config.vidya_length, 50)
        self.assertEqual(strategy.config.momentum_period, 9)
        self.assertEqual(strategy.config.order_fraction, 0.04)
        self.assertEqual(strategy.config.max_entries, 25)

    def test_vidya_initializes_with_sma_then_uses_absolute_cmo(self):
        vidya = _Vidya(length=3, momentum_period=2)
        vidya.update(10.0)
        vidya.update(11.0)
        self.assertFalse(vidya.initialized)
        vidya.update(12.0)
        self.assertTrue(vidya.initialized)
        self.assertAlmostEqual(vidya.value, 11.0)
        vidya.update(13.0)
        self.assertAlmostEqual(vidya.value, 12.0)

    def test_vidya_flat_momentum_keeps_previous_value(self):
        vidya = _Vidya(length=2, momentum_period=2)
        vidya.update(10.0)
        vidya.update(10.0)
        vidya.update(10.0)
        self.assertEqual(vidya.value, 10.0)

    def test_slope_signal_is_long_only_entry_and_flat_exit_direction(self):
        self.assertEqual(_slope_signal(None, 10.0), 0)
        self.assertEqual(_slope_signal(10.0, 11.0), 1)
        self.assertEqual(_slope_signal(11.0, 10.0), -1)
        self.assertEqual(_slope_signal(10.0, 10.0), 0)

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = preset["strategy"]
        config = VidyaTrendStrategyConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            vidya_length=strategy_data["vidya_length"],
            momentum_period=strategy_data["momentum_period"],
            max_entries=strategy_data["max_entries"],
            warmup_days=strategy_data["warmup_days"],
            stop_loss_pct=strategy_data["stop_loss_pct"],
            initial_capital=strategy_data["initial_capital"],
            leverage=strategy_data["leverage"],
            order_fraction=strategy_data["order_fraction"],
            max_equivalent_leverage=strategy_data["max_equivalent_leverage"],
            max_total_exposure_fraction=strategy_data["max_total_exposure_fraction"],
        )
        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.warmup_days * 24, config.vidya_length)
        self.assertFalse(preset["backtest"]["download"])

    def test_discovery_resolves_package(self):
        descriptor = resolve_strategy(
            "vidya_trend_strategy",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, VidyaTrendStrategy)
        self.assertIs(descriptor.config_cls, VidyaTrendStrategyConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.vidya_trend_strategy import strategy as _module
from strategies.vidya_trend_strategy.strategy import VidyaTrendStrategy as _Strategy
from strategies.vidya_trend_strategy.strategy import VidyaTrendStrategyConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]
_SLUG = "vidya-trend-strategy"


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


def _size(stub, *, equity=None, gross=0.0, reserved=0.0, **kwargs):
    snapshot = _NS(current_equity=equity or stub.config.initial_capital,
                   current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, 100.0, **kwargs)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=50.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=50.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _SLUG == _module.STRATEGY_SLUG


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
    assert event["strategy_slug"] == _SLUG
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
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"order_fraction": 0.05},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _v3_preset()
    strategy = _Strategy(_v3_config())
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text())
    assert manifest["slug"] == _SLUG
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant.get("venues", {}).values():
            assert venue["default_leverage"] == strategy.config.leverage
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is False
    for legacy in ("notional_fraction", "quantity", "trade_size"):
        assert legacy not in preset["strategy"]
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage * strategy.config.order_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for stop in ("stop_loss_pct",):
        assert definitions[stop]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- behaviour ----------------------------------------------------------------------

_INSTR = "X-PERP.BINANCE"


def _mbar(high=101.0, low=99.0, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(close),
               volume=f(1.0), ts_event=10**18)


def _stub(*, long=False, avg=100.0, record=True, pending=False, signal=0, count=0):
    calls = []
    live = {"long": long, "pending": pending, "signal": signal,
            "positions": [_NS(avg_px_open=avg)] if long and record else []}
    stub = _NS(
        id="S-1", signal_bar_type="BT", instrument=object(),
        config=_NS(instrument_id=_INSTR, stop_loss_pct=5.0, max_entries=25),
        portfolio=_NS(is_net_long=lambda i: live["long"]),
        cache=_NS(positions_open=lambda **kw: live["positions"]),
        _exit_pending=False, _entry_count=count,
        _advance=lambda bar, emit_signal: live["signal"],
        _has_pending=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
        _enter=lambda price: calls.append(("enter", price)),
    )
    for name in ("_stop_hit", "_latch_exit"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def test_rising_bar_adds_one_leg_until_max_entries():
    stub, calls, _ = _stub(signal=1)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("enter", 100.0)]
    stub, calls, _ = _stub(long=True, signal=1, count=24)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("enter", 100.0)]
    stub, calls, _ = _stub(long=True, signal=1, count=25)
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


def test_falling_bar_closes_reduce_only_and_resets_legs():
    stub, calls, _ = _stub(long=True, signal=-1, count=7)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("close", True)] and stub._entry_count == 0


def test_last_allowed_leg_succeeds_and_next_leg_rejected(capsys):
    stub = _sizing_stub()
    # Exercise this ladder boundary with an explicit current-core leverage cap.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    cfg = stub.config
    leg = cfg.initial_capital * cfg.leverage * cfg.order_fraction
    assert cfg.order_fraction * cfg.max_entries <= cfg.max_total_exposure_fraction
    last = _size(stub, gross=leg * (cfg.max_entries - 1))
    assert last is not None and _event(capsys)["event"] == "order_sizing.approved"
    assert _size(stub, gross=leg * cfg.max_entries) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    # A reserved (unfilled) leg counts like a filled one.
    assert _size(stub, gross=leg * (cfg.max_entries - 1), reserved=leg) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def test_stop_from_actual_fill_latches_and_blocks_legs():
    stub, calls, live = _stub(long=True, signal=1, count=3)
    _Strategy.on_bar(stub, _mbar(low=95.01))
    assert calls == [("enter", 100.0)]
    calls.clear()
    _Strategy.on_bar(stub, _mbar(low=95.0))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    live.update(long=False, positions=[], pending=True)
    _Strategy.on_bar(stub, _mbar())
    assert stub._exit_pending and ("enter", 100.0) not in calls
    live["pending"] = False
    live["signal"] = 0
    _Strategy.on_bar(stub, _mbar())
    assert not stub._exit_pending and stub._entry_count == 0


def test_restart_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _stub(long=True, avg=200.0)
    _Strategy.on_bar(stub, _mbar(high=201.0, low=190.5, close=199.0))
    assert calls == []
    _Strategy.on_bar(stub, _mbar(high=201.0, low=190.0, close=199.0))
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _stub(long=True, record=False)
    _Strategy.on_bar(stub, _mbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_pending_order_blocks_leg():
    stub, calls, _ = _stub(pending=True, signal=1)
    _Strategy.on_bar(stub, _mbar())
    assert calls == []


def test_on_stop_cancels_and_closes_reduce_only():
    stub, calls, _ = _stub(long=True)
    stub.unsubscribe_bars = lambda bt: calls.append(("unsubscribe",))
    _Strategy.on_stop(stub)
    assert calls[:2] == [("cancel",), ("close", True)]


if __name__ == "__main__":
    unittest.main()

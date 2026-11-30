import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.momentum_indicator_trend_following import MomentumIndicatorTrendFollowing
from strategies.momentum_indicator_trend_following import MomentumIndicatorTrendFollowingConfig


class MomentumIndicatorTrendFollowingTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = MomentumIndicatorTrendFollowingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            trading_mode="Unitrend",
            leverage=1.0,
            risk_pct=1.0,
            take_profit_factor=2.0,
            rsi_length=50,
            rsi_momentum_length=24,
            price_trend_length=50,
            rsi_threshold=45.0,
            initial_capital=50000.0,
            order_fraction=1.0,
        )
        strategy = MomentumIndicatorTrendFollowing(config)
        self.assertEqual(strategy.config.trading_mode, "Unitrend")
        self.assertEqual(float(strategy.config.order_fraction), 1.0)

    def test_signal_score_matches_fmz_two_of_three_rule(self) -> None:
        score = MomentumIndicatorTrendFollowing._signal_score(
            rsi_value=46.0,
            rsi_ema=51.0,
            rsi_sma=50.0,
            price_ema=99.0,
            price_sma=100.0,
            rsi_threshold=45.0,
        )
        self.assertEqual(score, 2)
        self.assertGreater(score, 1)

    def test_exit_levels_match_fmz_stop_and_target(self) -> None:
        stop = MomentumIndicatorTrendFollowing._exit_reason(
            entry_price=100.0,
            bar_high=101.0,
            bar_low=99.0,
            risk_pct=1.0,
            take_profit_factor=2.0,
        )
        target = MomentumIndicatorTrendFollowing._exit_reason(
            entry_price=100.0,
            bar_high=102.0,
            bar_low=99.5,
            risk_pct=1.0,
            take_profit_factor=2.0,
        )
        self.assertEqual(stop, "stop")
        self.assertEqual(target, "target")

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = MomentumIndicatorTrendFollowingConfig(**strategy_data)
        self.assertEqual(str(config.instrument_id), strategy_data["instrument_id"])
        self.assertEqual(str(config.bar_type), strategy_data["bar_type"])
        self.assertEqual(payload["backtest"]["days"], 90)
        self.assertEqual(payload["backtest"]["markets"][0]["bar_type"], strategy_data["bar_type"])

    def test_discovery_resolves_package(self) -> None:
        descriptor = resolve_strategy(
            "momentum_indicator_trend_following",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, MomentumIndicatorTrendFollowing)
        self.assertIs(descriptor.config_cls, MomentumIndicatorTrendFollowingConfig)


if __name__ == "__main__":
    unittest.main()


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest as _pytest
from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.enums import OrderSide as _Side
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.momentum_indicator_trend_following import strategy as _module

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.MomentumIndicatorTrendFollowing
_CFG = _module.MomentumIndicatorTrendFollowingConfig
_SLUG = "momentum-indicator-trend-following"
_INSTRUMENT = "X.BINANCE"


def _preset(name: str = "default") -> dict:
    return _json.loads((_PACKAGE / f"configs/{name}.json").read_text())


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return _CFG(**cfg)


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(current_equity=equity or stub.config.initial_capital,
                   current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _CLS._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    base = {"initial_capital": 100000.0, "order_fraction": 0.3, "max_equivalent_leverage": 5.0,
            "max_total_exposure_fraction": 1.0}
    one = _size(_sizing_stub(leverage=1.0, **base))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, **base))
    _event(capsys)
    expected = 100000.0 * 0.3 / (100.0 * 2.0)
    assert float(one) == _pytest.approx(expected, abs=0.01)
    assert float(two) == _pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _SLUG
    preset_qty = _size(_sizing_stub())
    _event(capsys)
    preset_expected = cfg["initial_capital"] * cfg["leverage"] * cfg["order_fraction"] / 200.0
    assert float(preset_qty) == _pytest.approx(preset_expected, abs=0.01)


@_pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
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


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = _CLS(_config())
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant.get("venues", {}).values():
            assert strategy.config.initial_capital == venue["starting_balance"]
            assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == _pytest.approx(1.0)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    allowed = {"name", "path", "role", "value_source", "editable", "value_type", "unit",
               "constraints", "description"}
    for definition in definitions.values():
        assert set(definition) <= allowed
        assert definition["value_type"] in {"number", "integer", "boolean", "string"}
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["risk_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert all(len(item) <= 256 for item in manifest["limitations"] + manifest["capabilities"])


def _vbar(high=101.0, low=99.0, close=100.0, open_=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(open_),
               volume=f(1.0), ts_event=0)

def _stub(*, long=False, short=False, avg=100.0, record=True, pending=False, buy=True):
    calls = []
    state = {"long": long, "short": short, "pending": pending,
             "positions": [_NS(avg_px_open=avg)] if (long or short) and record else []}
    full = _config()
    fields = {k: getattr(full, k) for k in full.__struct_fields__}
    fields.update(instrument_id=_INSTRUMENT)
    stub = _NS(
        id="S-1", config=_NS(**fields), instrument=object(), signal_bar_type="BT",
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"],
                  orders_open=lambda **kw: [1] if state["pending"] else [],
                  orders_inflight=lambda **kw: []),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only=False: calls.append(("close", reduce_only)),
        order_factory=_NS(market=lambda **kw: kw),
        submit_order=lambda order: calls.append(("enter", order["order_side"])),
        _qty=lambda price: 1.0, _exit_pending=False,
        _advance_signal=lambda close: state.get("buy", buy),
        _exit_reason=_CLS._exit_reason,
    )
    for name in ("_has_pending", "_latch_exit", "_exit_hit", "on_bar"):
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    return stub, calls, state


def test_v3_flat_signal_enters_long_only_when_flat_without_pending():
    stub, calls, _ = _stub()
    stub.on_bar(_vbar())
    assert calls == [("enter", _Side.BUY)]
    stub, calls, _ = _stub(pending=True)
    stub.on_bar(_vbar())
    assert calls == []
    stub, calls, _ = _stub(long=True)
    stub.on_bar(_vbar(low=99.5, high=100.5))
    assert calls == []


def test_v3_stop_from_actual_fill_latches_reduce_only_close():
    pct = _preset()["strategy"]["risk_pct"]
    stub, calls, state = _stub(long=True, avg=100.0)
    stub.on_bar(_vbar(low=100.0 - pct + 0.01, high=100.5))
    assert calls == []
    stub.on_bar(_vbar(low=100.0 - pct, high=100.5))
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    state.update(long=False, positions=[], pending=True)
    stub.on_bar(_vbar())
    assert stub._exit_pending and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    stub.on_bar(_vbar())
    assert not stub._exit_pending and calls[-1] == ("enter", _Side.BUY)


def test_v3_target_exit_uses_actual_fill():
    cfg = _preset()["strategy"]
    target = 100.0 + cfg["risk_pct"] * cfg["take_profit_factor"]
    stub, calls, _ = _stub(long=True, avg=100.0, buy=False)
    stub.on_bar(_vbar(high=target - 0.01, low=99.5))
    assert calls == []
    stub.on_bar(_vbar(high=target, low=99.5))
    assert calls == [("cancel",), ("close", True)]


def test_v3_restart_position_rebuilds_stop_from_avg_px_open_or_is_closed():
    pct = _preset()["strategy"]["risk_pct"]
    stub, calls, _ = _stub(long=True, avg=200.0, buy=False)
    stub.on_bar(_vbar(low=200.0 * (1 - pct / 100.0), high=200.5, close=199.0))
    assert calls == [("cancel",), ("close", True)]
    stub, calls, _ = _stub(long=True, record=False, buy=False)
    stub.on_bar(_vbar())
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


@_pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"risk_pct": 0.05},
    {"risk_pct": 100.0},
    {"trading_mode": "Sometimes"},
])
def test_v3_invalid_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _CLS(_config(**overrides))

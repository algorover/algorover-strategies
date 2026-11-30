from __future__ import annotations

import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from algorover_backtest_core.discovery import resolve_strategy
from strategies.momentum_capture_channel.strategy import MomentumCaptureChannelConfig
from strategies.momentum_capture_channel.strategy import MomentumCaptureSignalState


class MomentumCaptureSignalStateTest(unittest.TestCase):
    def make_state(
        self,
        *,
        long_only: bool = False,
        use_stop_loss: bool = False,
    ) -> MomentumCaptureSignalState:
        return MomentumCaptureSignalState(3, 3, long_only, 5.0, use_stop_loss)

    def warm(self, state: MomentumCaptureSignalState) -> None:
        for high, low, close in [(10.0, 5.0, 7.0), (11.0, 6.0, 8.0), (12.0, 7.0, 9.0)]:
            self.assertIsNone(state.update(high, low, close, None, None))

    def test_source_defaults_construct_explicitly(self) -> None:
        config = MomentumCaptureChannelConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            high_period=10,
            low_period=10,
            long_only=False,
            stop_loss_pct=5.0,
        )

        self.assertEqual(config.high_period, 10)
        self.assertEqual(config.low_period, 10)
        self.assertFalse(config.long_only)
        self.assertEqual(config.stop_loss_pct, 5.0)
        self.assertEqual(config.order_fraction, 0.1)

    def test_close_above_previous_upper_enters_long(self) -> None:
        state = self.make_state()
        self.warm(state)

        decision = state.update(13.0, 8.0, 12.5, None, None)

        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(decision.target_side, "LONG")
        self.assertEqual(decision.reason, "upper_breakout")

    def test_long_exits_below_current_baseline(self) -> None:
        state = self.make_state()
        self.warm(state)

        decision = state.update(12.0, 4.0, 7.5, "LONG", 9.0)

        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(decision.target_side, "FLAT")
        self.assertEqual(decision.reason, "long_baseline_exit")

    def test_lower_breakout_reverses_long_to_short(self) -> None:
        state = self.make_state()
        self.warm(state)

        decision = state.update(12.0, 4.0, 4.5, "LONG", 9.0)

        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(decision.target_side, "SHORT")
        self.assertEqual(decision.reason, "lower_breakout")

    def test_current_baseline_excludes_the_expired_oldest_bar(self) -> None:
        state = self.make_state()
        self.warm(state)

        decision = state.update(13.0, 8.0, 9.25, "SHORT", 8.0)

        self.assertIsNone(decision)

    def test_long_only_mode_never_enters_short(self) -> None:
        state = self.make_state(long_only=True)
        self.warm(state)

        decision = state.update(12.0, 4.0, 4.5, None, None)

        self.assertIsNone(decision)

    def test_fixed_stop_closes_long_from_bar_low(self) -> None:
        state = self.make_state(use_stop_loss=True)
        self.warm(state)

        decision = state.update(12.0, 9.4, 10.0, "LONG", 10.0)

        self.assertIsNotNone(decision)
        assert decision is not None
        self.assertEqual(decision.target_side, "FLAT")
        self.assertEqual(decision.reason, "stop_loss")


class MomentumCapturePackageTest(unittest.TestCase):
    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        market = payload["backtest"]["markets"][0]

        config = MomentumCaptureChannelConfig(
            instrument_id=InstrumentId.from_str(strategy["instrument_id"]),
            bar_type=BarType.from_str(strategy["bar_type"]),
            high_period=strategy["high_period"],
            low_period=strategy["low_period"],
            long_only=strategy["long_only"],
            stop_loss_pct=strategy["stop_loss_pct"],
            order_fraction=strategy["order_fraction"],
            leverage=strategy["leverage"],
            max_total_exposure_fraction=strategy["max_total_exposure_fraction"],
            warmup_days=strategy["warmup_days"],
        )

        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 24, max(config.high_period, config.low_period))

    def test_local_discovery_resolves_package(self) -> None:
        resolved = resolve_strategy(
            "momentum_capture_channel",
            strategies_root=Path(__file__).resolve().parents[2],
        )

        self.assertIs(resolved.strategy_cls, resolve_strategy(
            "momentum_capture_channel",
            strategies_root=Path(__file__).resolve().parents[2],
        ).strategy_cls)
        self.assertEqual(resolved.strategy_cls.__name__, "MomentumCaptureChannel")
        self.assertEqual(resolved.config_cls.__name__, "MomentumCaptureChannelConfig")


if __name__ == "__main__":
    unittest.main()


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType, SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest as _pytest
from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.enums import OrderSide as _Side
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.momentum_capture_channel import strategy as _module

_PACKAGE = _Path(__file__).resolve().parents[1]
_CLS = _module.MomentumCaptureChannel
_CFG = _module.MomentumCaptureChannelConfig
_SLUG = "momentum-capture-channel"
_INSTRUMENT = "ETHUSDT-PERP.BINANCE"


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
    snapshot = _NS(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _CLS._quantity(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0, max_total_exposure_fraction=1.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0, max_total_exposure_fraction=1.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == _pytest.approx(expected, abs=0.01)
    assert float(two) == _pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _SLUG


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
    assert strategy.config.leverage == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == _pytest.approx(1.0)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


def _price(value):
    return _NS(as_double=lambda: value)


def _market_bar(high, low, close, open_=None):
    return _NS(high=_price(high), low=_price(low), close=_price(close),
               open=_price(close if open_ is None else open_))


def _stub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [_NS(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions,
             "long": long, "short": short, "pending": pending}
    stub = _NS(
        id="S-1", instrument=object(),
        config=_NS(**{**_preset()["strategy"], "instrument_id": _INSTRUMENT}),
        portfolio=_NS(is_net_long=lambda i: state["long"], is_net_short=lambda i: state["short"]),
        cache=_NS(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: state["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_set_target"):
        setattr(stub, name, _MethodType(getattr(_CLS, name), stub))
    return stub, calls, state


def _decision(target):
    return _module.ChannelDecision(target, "test")


def test_v3_flat_entry_and_baseline_exit_reduce_only():
    stub, calls, _ = _stub()
    _CLS._trade(stub, _market_bar(101.0, 99.0, 100.0), None, _decision("SHORT"))
    assert calls == [("enter", _Side.SELL, 100.0)]
    stub, calls, _ = _stub(long=True)
    _CLS._trade(stub, _market_bar(101.0, 99.0, 100.0), "LONG", _decision("FLAT"))
    assert calls == [("close", _INSTRUMENT, True)] and stub._deferred_entry is None


def test_v3_reversal_does_not_open_while_opposite_side_is_open():
    stub, calls, state = _stub(long=True)
    _CLS._trade(stub, _market_bar(101.0, 99.0, 100.0), "LONG", _decision("SHORT"))
    assert calls == [("close", _INSTRUMENT, True)]
    assert stub._deferred_entry == (_Side.SELL, 100.0)
    event = _NS(instrument_id=_INSTRUMENT)
    _CLS.on_position_closed(stub, event)
    assert not [c for c in calls if c[0] == "enter"] and stub._deferred_entry is None
    stub._deferred_entry = (_Side.SELL, 100.0)
    state["positions"] = []
    _CLS.on_position_closed(stub, event)
    assert calls[-1] == ("enter", _Side.SELL, 100.0)


def test_v3_long_and_short_stop_cancel_close_reduce_only_and_latch():
    pct = _preset()["strategy"]["stop_loss_pct"]
    stub, calls, _ = _stub(long=True)
    _CLS._trade(stub, _market_bar(101.0, 100.0 - pct + 0.01, 100.0), "LONG", None)
    assert calls == [] and stub._exit_pending is False
    _CLS._trade(stub, _market_bar(101.0, 100.0 - pct, 100.0 - pct), "LONG", _decision("SHORT"))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None
    stub, calls, _ = _stub(short=True)
    _CLS._trade(stub, _market_bar(100.0 + pct, 99.0, 100.0 + pct), "SHORT", _decision("LONG"))
    assert calls == [("cancel", _INSTRUMENT), ("close", _INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_v3_restart_position_stop_rebuilt_from_avg_px_open_or_closed():
    pct = _preset()["strategy"]["stop_loss_pct"]
    stub, calls, _ = _stub(short=True, avg_px_open=200.0)
    _CLS._trade(stub, _market_bar(200.0 * (1 + pct / 100.0), 199.0, 201.0), "SHORT", None)
    assert ("close", _INSTRUMENT, True) in calls and stub._exit_pending is True
    stub, calls, _ = _stub(long=True, open_positions=[])
    _CLS._trade(stub, _market_bar(101.0, 99.0, 100.0), "LONG", None)
    assert ("close", _INSTRUMENT, True) in calls and stub._exit_pending is True


def test_v3_exit_latch_holds_until_flat_without_pending():
    stub, calls, state = _stub(pending=True)
    stub._exit_pending = True
    _CLS._trade(stub, _market_bar(101.0, 99.0, 100.0), None, _decision("LONG"))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    state["pending"] = False
    _CLS._trade(stub, _market_bar(101.0, 99.0, 100.0), None, _decision("LONG"))
    assert stub._exit_pending is False and calls[-1] == ("enter", _Side.BUY, 100.0)


@_pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.2, "max_total_exposure_fraction": 0.12},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_v3_invalid_config_rejected(overrides):
    with _pytest.raises(ValueError):
        _CLS(_config(**overrides))

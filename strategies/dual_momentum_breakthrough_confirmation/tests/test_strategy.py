import json
import unittest
from pathlib import Path

from algorover_backtest_core.discovery import resolve_strategy
from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dual_momentum_breakthrough_confirmation import (
    DualMomentumBreakthroughConfirmation,
    DualMomentumBreakthroughConfirmationConfig,
)


class StrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = DualMomentumBreakthroughConfirmationConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
            ),
            wpr_length=30,
            wpr_upper=-20,
            wpr_lower=-80,
            rsi_length=7,
            rsi_upper=80,
            rsi_lower=20,
            warmup_days=2,
        )
        strategy = DualMomentumBreakthroughConfirmation(config)
        self.assertEqual(strategy.config.wpr_length, 30)
        self.assertEqual(strategy.config.rsi_length, 7)

    def test_cross_signal_requires_simultaneous_crossings(self):
        signal = DualMomentumBreakthroughConfirmation._cross_signal(
            -81.0,
            -79.0,
            19.0,
            21.0,
            wpr_lower=-80.0,
            wpr_upper=-20.0,
            rsi_lower=20.0,
            rsi_upper=80.0,
        )
        self.assertEqual(signal, 1)
        self.assertEqual(
            DualMomentumBreakthroughConfirmation._cross_signal(
                -81.0,
                -79.0,
                21.0,
                22.0,
                wpr_lower=-80.0,
                wpr_upper=-20.0,
                rsi_lower=20.0,
                rsi_upper=80.0,
            ),
            0,
        )

    def test_cross_signal_preserves_short_direction(self):
        signal = DualMomentumBreakthroughConfirmation._cross_signal(
            -19.0,
            -21.0,
            81.0,
            79.0,
            wpr_lower=-80.0,
            wpr_upper=-20.0,
            rsi_lower=20.0,
            rsi_upper=80.0,
        )
        self.assertEqual(signal, -1)

    def test_default_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_values = payload["strategy"]
        config = DualMomentumBreakthroughConfirmationConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            **{
                key: value
                for key, value in strategy_values.items()
                if key not in {"instrument_id", "bar_type"}
            },
        )
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreater(config.warmup_days, 0)

    def test_local_discovery(self):
        descriptor = resolve_strategy(
            "dual_momentum_breakthrough_confirmation",
            strategies_root=Path(__file__).resolve().parents[2],
        )
        self.assertIs(descriptor.strategy_cls, DualMomentumBreakthroughConfirmation)
        self.assertIs(descriptor.config_cls, DualMomentumBreakthroughConfirmationConfig)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide

from strategies.dual_momentum_breakthrough_confirmation import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
CLS = DualMomentumBreakthroughConfirmation


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = CLS._quantity(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    stub = _sizing_stub(leverage=1.0, max_equivalent_leverage=5.0)
    cfg = stub.config
    one = _size(stub)
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = cfg.initial_capital * 1.0 * cfg.order_fraction / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _manifest()["slug"] == strategy_module.STRATEGY_SLUG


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
    assert len(calls) == 1
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return DualMomentumBreakthroughConfirmationConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = CLS(_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue.get("default_leverage", 1.0)
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is True
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    # Legacy 1 BTC at the benchmark-window median close 63924.6 on 100000 x 1.
    assert strategy.config.order_fraction == pytest.approx(63924.6 / 100000.0)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


INSTRUMENT = "BTCUSDT-PERP.BINANCE"
BAR_TYPE = "BAR"


def _bar_stub(*, long=False, short=False, pending=False, signal=0, avg_px_open=100.0,
              open_positions=None):
    calls = []
    holder = {"long": long, "short": short, "pending": pending, "signal": signal,
              "positions": ([SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else [])
              if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR_TYPE, instrument=object(),
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=5.0),
        _advance=lambda bar: holder["signal"],
        portfolio=SimpleNamespace(is_net_long=lambda i: holder["long"],
                                  is_net_short=lambda i: holder["short"]),
        cache=SimpleNamespace(positions_open=lambda **kw: holder["positions"]),
        _exit_pending=False, _deferred_entry=None,
        _has_pending=lambda: holder["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("on_bar", "_stop_hit", "_latch_exit", "_is_flat", "on_position_closed"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, holder


def _bar(high, low, close):
    value = lambda v: SimpleNamespace(as_double=lambda: v)
    return SimpleNamespace(bar_type=BAR_TYPE, high=value(high), low=value(low), close=value(close))


def test_stop_loss_latches_reduce_only_close_until_flat():
    stub, calls, holder = _bar_stub(long=True)
    stub.on_bar(_bar(101.0, 95.01, 97.0))
    assert calls == []
    stub.on_bar(_bar(101.0, 95.0, 97.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    holder.update(long=False, positions=[], pending=True, signal=1)
    stub.on_bar(_bar(101.0, 95.0, 97.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    holder["pending"] = False
    stub.on_bar(_bar(101.0, 95.0, 97.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 97.0)


def test_short_stop_uses_high_from_actual_entry():
    stub, calls, _ = _bar_stub(short=True)
    stub.on_bar(_bar(104.99, 99.0, 100.0))
    assert calls == []
    stub.on_bar(_bar(105.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    stub.on_bar(_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, holder = _bar_stub(long=True, signal=-1)
    stub.on_bar(_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    event = SimpleNamespace(instrument_id=INSTRUMENT)
    stub.on_position_closed(event)  # still open: no entry
    assert not [c for c in calls if c[0] == "enter"]
    stub.on_bar(_bar(101.0, 99.0, 100.0))
    holder.update(long=False, positions=[])
    stub.on_position_closed(event)
    assert calls[-1] == ("enter", OrderSide.SELL, 100.0)


def test_same_side_signal_does_not_add():
    stub, calls, _ = _bar_stub(long=True, signal=1)
    stub.on_bar(_bar(101.0, 99.0, 100.0))
    assert calls == []


@pytest.mark.parametrize("overrides", [
    {"max_total_exposure_fraction": 0.5},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config(**overrides))

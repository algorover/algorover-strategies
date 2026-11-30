import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.dynamic_breakout_trend_following import (
    DynamicBreakoutTrendFollowing,
    DynamicBreakoutTrendFollowingConfig,
)


class DynamicBreakoutTrendFollowingTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = DynamicBreakoutTrendFollowingConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL"),
            length=20,
            stop_loss_pct=1.0,
        )

        strategy = DynamicBreakoutTrendFollowing(config)

        self.assertEqual(strategy.config.length, 20)
        self.assertEqual(strategy.config.stop_loss_pct, 1.0)

    def test_breakout_uses_only_prior_channel(self):
        highs = tuple(float(value) for value in range(101, 121))
        lows = tuple(float(value) for value in range(81, 101))

        self.assertEqual(
            DynamicBreakoutTrendFollowing._breakout_signal(
                previous_highs=highs,
                previous_lows=lows,
                close=121.0,
                length=20,
            ),
            1,
        )
        self.assertEqual(
            DynamicBreakoutTrendFollowing._breakout_signal(
                previous_highs=highs,
                previous_lows=lows,
                close=80.0,
                length=20,
            ),
            -1,
        )
        self.assertEqual(
            DynamicBreakoutTrendFollowing._breakout_signal(
                previous_highs=highs,
                previous_lows=lows,
                close=110.0,
                length=20,
            ),
            0,
        )

    def test_exit_levels_preserve_two_to_one_ratio(self):
        exit_reason = DynamicBreakoutTrendFollowing._exit_reason

        self.assertEqual(
            exit_reason(
                side=1,
                entry_reference=100.0,
                open_=100.0,
                high=102.1,
                low=99.5,
                stop_loss_pct=1.0,
            ),
            "target",
        )
        self.assertEqual(
            exit_reason(
                side=-1,
                entry_reference=100.0,
                open_=100.0,
                high=101.1,
                low=99.5,
                stop_loss_pct=1.0,
            ),
            "stop",
        )

    def test_default_preset_is_loadable_and_consistent(self):
        preset_path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(preset_path.read_text(encoding="utf-8"))
        strategy_values = preset["strategy"]

        config = DynamicBreakoutTrendFollowingConfig(
            instrument_id=InstrumentId.from_str(strategy_values["instrument_id"]),
            bar_type=BarType.from_str(strategy_values["bar_type"]),
            length=strategy_values["length"],
            stop_loss_pct=strategy_values["stop_loss_pct"],
            warmup_days=strategy_values["warmup_days"],
        )

        market = preset["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertGreaterEqual(config.warmup_days * 24, config.length * 2)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.dynamic_breakout_trend_following import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
V3_INSTRUMENT = "SOLUSDT-PERP.BINANCE"
V3_BAR = BarType.from_str("SOLUSDT-PERP.BINANCE-2-HOUR-LAST-EXTERNAL")


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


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
        result = DynamicBreakoutTrendFollowing._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "dynamic-breakout-trend-following"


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


def _bar_stub(*, long=False, short=False, pending=False, signal=0, reference=100.0):
    calls = []
    positions = [SimpleNamespace(avg_px_open=100.0)] if (long or short) else []
    store = {"positions": positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=V3_BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=V3_INSTRUMENT, stop_loss_pct=1.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: store["positions"]),
        _exit_pending=False, _deferred_entry=None, _entry_reference=reference,
        _advance_channel=lambda high, low, close: signal,
        _exit_reason=DynamicBreakoutTrendFollowing._exit_reason,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_latch_exit", "_is_flat"):
        setattr(stub, name, MethodType(getattr(DynamicBreakoutTrendFollowing, name), stub))
    return stub, calls, store


def _market_bar(open_, high, low, close):
    return SimpleNamespace(bar_type=V3_BAR, open=SimpleNamespace(as_double=lambda: open_),
                           high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, store = _bar_stub(short=True, signal=1)
    DynamicBreakoutTrendFollowing.on_bar(stub, _market_bar(100.0, 100.5, 99.5, 100.4))
    assert calls == [("close", V3_INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.4)
    DynamicBreakoutTrendFollowing.on_position_closed(stub, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub._deferred_entry = (OrderSide.BUY, 100.4)
    store["positions"] = []
    DynamicBreakoutTrendFollowing.on_position_closed(stub, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.4)


def test_deferred_flip_not_opened_with_pending_orders():
    stub, calls, store = _bar_stub(short=True, signal=1)
    DynamicBreakoutTrendFollowing.on_bar(stub, _market_bar(100.0, 100.5, 99.5, 100.4))
    store["positions"] = []
    stub._has_pending = lambda: True
    DynamicBreakoutTrendFollowing.on_position_closed(stub, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]


def test_stop_cancels_closes_reduce_only_and_latches():
    stub, calls, _ = _bar_stub(long=True, signal=-1)
    DynamicBreakoutTrendFollowing.on_bar(stub, _market_bar(99.5, 99.8, 98.9, 99.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_position_without_exit_reference_is_closed():
    stub, calls, _ = _bar_stub(long=True, reference=None)
    DynamicBreakoutTrendFollowing.on_bar(stub, _market_bar(100.0, 100.5, 99.5, 100.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_same_direction_breakout_refreshes_reference_without_adding():
    stub, calls, _ = _bar_stub(long=True, signal=1)
    DynamicBreakoutTrendFollowing.on_bar(stub, _market_bar(100.0, 101.0, 99.5, 100.8))
    assert calls == [] and stub._entry_reference == 100.8


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signal=1, reference=None)
    stub._exit_pending = True
    DynamicBreakoutTrendFollowing.on_bar(stub, _market_bar(100.0, 100.5, 99.5, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    DynamicBreakoutTrendFollowing.on_bar(stub, _market_bar(100.0, 100.5, 99.5, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return DynamicBreakoutTrendFollowingConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.001},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 50.0},
    {"max_total_exposure_fraction": 1.5},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        DynamicBreakoutTrendFollowing(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = DynamicBreakoutTrendFollowing(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds

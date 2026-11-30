import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_crossover_trend_following import (
    EmaCrossoverTrendFollowing,
    EmaCrossoverTrendFollowingConfig,
)


def _bar(
    bar_type: BarType,
    *,
    open_: float,
    high: float,
    low: float,
    close: float,
) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1.0"),
        ts_event=3_600_000_000_000,
        ts_init=3_600_000_000_000,
    )


class StrategyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.instrument_id = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
        self.bar_type = BarType.from_str(
            "BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL",
        )

    def test_fmz_defaults_construct_explicitly(self) -> None:
        config = EmaCrossoverTrendFollowingConfig(
            instrument_id=self.instrument_id,
            bar_type=self.bar_type,
            ema_fast=9,
            ema_slow=21,
            stop_loss_pct=1.0,
            take_profit_pct=2.0,
        )
        strategy = EmaCrossoverTrendFollowing(config)
        self.assertEqual(strategy.config.ema_fast, 9)
        self.assertEqual(strategy.config.ema_slow, 21)
        self.assertEqual(strategy.config.stop_loss_pct, 1.0)
        self.assertEqual(strategy.config.take_profit_pct, 2.0)

    def test_signal_direction_and_close_confirmation(self) -> None:
        helper = EmaCrossoverTrendFollowing._cross_signals
        self.assertEqual(helper(9.0, 10.0, 11.0, 10.0, 12.0), (True, False))
        self.assertEqual(helper(11.0, 10.0, 9.0, 10.0, 8.0), (False, True))
        self.assertEqual(helper(9.0, 10.0, 11.0, 10.0, 9.0), (False, False))
        self.assertEqual(helper(11.0, 10.0, 9.0, 10.0, 11.0), (False, False))

    def test_rolling_long_exit_levels_use_previous_close(self) -> None:
        strategy = EmaCrossoverTrendFollowing(
            EmaCrossoverTrendFollowingConfig(
                instrument_id=self.instrument_id,
                bar_type=self.bar_type,
                stop_loss_pct=1.0,
                take_profit_pct=2.0,
            ),
        )
        stop_bar = _bar(
            self.bar_type,
            open_=100.0,
            high=101.0,
            low=98.9,
            close=99.5,
        )
        take_bar = _bar(
            self.bar_type,
            open_=100.0,
            high=102.1,
            low=99.5,
            close=101.0,
        )
        self.assertEqual(strategy._long_exit_reason(stop_bar, 100.0), "stop_loss")
        self.assertEqual(strategy._long_exit_reason(take_bar, 100.0), "take_profit")

    def test_default_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        preset = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = preset["strategy"]
        config = EmaCrossoverTrendFollowingConfig(
            instrument_id=InstrumentId.from_str(strategy_data["instrument_id"]),
            bar_type=BarType.from_str(strategy_data["bar_type"]),
            ema_fast=strategy_data["ema_fast"],
            ema_slow=strategy_data["ema_slow"],
            stop_loss_pct=strategy_data["stop_loss_pct"],
            take_profit_pct=strategy_data["take_profit_pct"],
            fill_stop_loss_pct=strategy_data["fill_stop_loss_pct"],
            warmup_days=strategy_data["warmup_days"],
        )
        self.assertLess(config.ema_fast, config.ema_slow)
        self.assertEqual(str(config.instrument_id), str(config.bar_type.instrument_id))
        self.assertEqual(
            preset["backtest"]["markets"][0]["bar_type"],
            strategy_data["bar_type"],
        )


# ============================================================ V3 managed runtime

import ast
import json
from pathlib import Path
from types import FunctionType, MethodType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from nautilus_trader.model.enums import OrderSide

from strategies.ema_crossover_trend_following import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
SLUG = "ema-crossover-trend-following"


def _preset() -> dict:
    return json.loads((PACKAGE / "configs" / "default.json").read_text(encoding="utf-8"))


def _manifest() -> dict:
    return json.loads((PACKAGE / "marketplace.json").read_text(encoding="utf-8"))


def _config(**overrides):
    values = dict(_preset()["strategy"])
    values["instrument_id"] = InstrumentId.from_str(values["instrument_id"])
    values["bar_type"] = BarType.from_str(values["bar_type"])
    values.update(overrides)
    return EmaCrossoverTrendFollowingConfig(**values)


def _sizing_stub(**overrides):
    cfg = dict(_preset()["strategy"])
    cfg.update(overrides)
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0, price=100.0):
    snapshot = SimpleNamespace(current_equity=equity or stub.config.initial_capital,
                               current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = EmaCrossoverTrendFollowing._quantity(stub, price)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=price)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


@pytest.mark.parametrize("leverage", [1.0, 2.0, 3.0])
def test_v3_sizing_linear_in_leverage_with_contract_multiplier(leverage, capsys):
    stub = _sizing_stub(leverage=leverage, max_equivalent_leverage=leverage)
    quantity = _size(stub)
    cfg = stub.config
    expected = cfg.initial_capital * leverage * cfg.order_fraction / (100.0 * 2.0)
    assert float(quantity) == pytest.approx(expected, abs=0.01)
    event = _event(capsys)
    assert event["event"] == "order_sizing.approved" and event["strategy_slug"] == SLUG


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    if kind == "position":
        result = _size(stub, gross=cap)
    elif kind == "reservation":
        result = _size(stub, reserved=cap)
    assert result is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_v3_every_sizing_call_passes_explicit_snapshot_and_no_balance_reads():
    tree = ast.parse((PACKAGE / "strategy.py").read_text(encoding="utf-8"))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
             and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _preset_manifest_common(directionality: str) -> tuple[dict, dict]:
    preset, manifest = _preset(), _manifest()
    EmaCrossoverTrendFollowing(_config())
    strategy = preset["strategy"]
    assert manifest["slug"] == SLUG == strategy_module.STRATEGY_SLUG
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert definitions.keys() == strategy.keys()
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    profile = manifest["execution_profile"]
    assert profile["default_leverage"] == profile["required_leverage"] == strategy["leverage"]
    assert profile["maximum_supported_leverage"] >= strategy["leverage"]
    assert profile["benchmark_directionality"] == directionality
    for venue in preset["backtest"]["venues"].values():
        assert venue["default_leverage"] == strategy["leverage"]
        assert venue["starting_balance"] == strategy["initial_capital"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant["venues"].values():
            assert venue["default_leverage"] == strategy["leverage"]
    assert 0 < strategy["order_fraction"] <= strategy["max_total_exposure_fraction"] <= 1
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    return preset, manifest


# ----------------------------------------------------------- order-flow harness


def _bar_ns(*, low=99.0, high=101.0, close=100.0, open_=100.0, ts=0):
    return SimpleNamespace(bar_type="signal", ts_event=ts,
                           low=SimpleNamespace(as_double=lambda: low),
                           high=SimpleNamespace(as_double=lambda: high),
                           close=SimpleNamespace(as_double=lambda: close),
                           open=SimpleNamespace(as_double=lambda: open_))


def _world(side=None, avg=100.0, pending=False, positions=None, qty=1.0):
    return SimpleNamespace(
        side=side, pending=pending,
        positions=positions if positions is not None else (
            [SimpleNamespace(is_long=side == "long", is_short=side == "short", avg_px_open=avg,
                             quantity=SimpleNamespace(as_double=lambda: qty))] if side else []),
    )


def _bind(stub, cls, world, calls):
    stub.id = "S-1"
    stub.signal_bar_type = "signal"
    stub.instrument = SimpleNamespace(multiplier=1.0, make_qty=lambda raw, round_down=False: raw,
                                      make_price=lambda raw: raw)
    stub.portfolio = SimpleNamespace(is_net_long=lambda i: world.side == "long",
                                     is_net_short=lambda i: world.side == "short")
    stub.cache = SimpleNamespace(positions_open=lambda **kw: list(world.positions),
                                 orders_open=lambda **kw: [object()] if world.pending else [],
                                 orders_inflight=lambda **kw: [])
    stub.cancel_all_orders = lambda i: calls.append(("cancel", i))
    stub.close_all_positions = lambda i, reduce_only: calls.append(("close", i, reduce_only))
    stub.submit_order = lambda order: calls.append(("submit", order))
    stub.unsubscribe_bars = lambda bar_type: calls.append(("unsubscribe", bar_type))
    stub.order_factory = SimpleNamespace(market=lambda **kw: SimpleNamespace(**kw),
                                         limit=lambda **kw: SimpleNamespace(**kw))
    for name, value in vars(cls).items():
        if isinstance(value, FunctionType) and name != "__init__":
            setattr(stub, name, MethodType(value, stub))
        elif isinstance(value, staticmethod):
            setattr(stub, name, value.__func__)
    return stub



def _harness(*, side=None, avg=100.0, pending=False, positions=None, signals=(False, False),
             reference=None):
    calls = []
    world = _world(side, avg, pending, positions)
    stub = SimpleNamespace(config=SimpleNamespace(instrument_id="TEST", stop_loss_pct=1.0,
                                                  take_profit_pct=2.0, fill_stop_loss_pct=5.0),
                           _exit_pending=False, _pending_entry=None,
                           _long_exit_reference=reference)
    _bind(stub, EmaCrossoverTrendFollowing, world, calls)
    stub._advance = lambda bar, trade: signals
    stub._quantity = Mock(return_value=3.0)
    return stub, calls, world


def test_v3_entry_sized_once_and_submitted():
    stub, calls, _ = _harness(signals=(True, False))
    stub.on_bar(_bar_ns(close=100.0))
    stub._quantity.assert_called_once_with(100.0)
    assert calls[0][0] == "submit" and calls[0][1].order_side == OrderSide.BUY
    assert stub._long_exit_reference == 100.0
    stub2, calls2, _ = _harness(signals=(False, True))
    stub2.on_bar(_bar_ns(close=100.0))
    assert calls2[0][1].order_side == OrderSide.SELL


def test_v3_no_second_entry_while_positioned_or_pending():
    stub, calls, _ = _harness(side="long", signals=(True, False))
    stub.on_bar(_bar_ns())
    stub2, calls2, _ = _harness(pending=True, signals=(True, False))
    stub2.on_bar(_bar_ns())
    stub._quantity.assert_not_called()
    stub2._quantity.assert_not_called()
    assert calls == [] and calls2 == []


def test_v3_reversal_closes_first_and_opens_only_when_flat():
    stub, calls, world = _harness(side="short", avg=100.0, signals=(True, False))
    stub.on_bar(_bar_ns(close=101.0))
    assert calls == [("close", "TEST", True)]
    stub._quantity.assert_not_called()
    world.pending = True
    world.side, world.positions = None, []
    stub.on_position_closed(object())
    stub._quantity.assert_not_called()
    world.pending = False
    stub.on_position_closed(object())
    stub._quantity.assert_called_once_with(101.0)
    assert calls[-1][0] == "submit" and calls[-1][1].order_side == OrderSide.BUY


def test_v3_source_rolling_bracket_kept_and_reduce_only():
    stub, calls, _ = _harness(side="long", avg=100.0, reference=100.0)
    stub.on_bar(_bar_ns(low=98.9, high=100.5, close=99.5))
    assert calls == [("close", "TEST", True)]
    assert stub._long_exit_reference is None and stub._exit_pending is False


@pytest.mark.parametrize("side,bar_kwargs,edge_kwargs", [
    ("long", {"low": 95.0}, {"low": 95.01}),
    ("short", {"high": 105.0}, {"high": 104.99}),
])
def test_v3_fill_stop_closes_reduce_only_and_latches(side, bar_kwargs, edge_kwargs):
    signal = (True, False) if side == "short" else (False, True)
    stub, calls, world = _harness(side=side, avg=100.0)
    stub.on_bar(_bar_ns(**edge_kwargs))
    assert calls == []
    stub._advance = lambda bar, trade: signal
    stub.on_bar(_bar_ns(**bar_kwargs))
    assert calls == [("cancel", "TEST"), ("close", "TEST", True)]
    assert stub._exit_pending is True and stub._pending_entry is None
    calls.clear()
    world.side, world.positions, world.pending = None, [], True
    stub.on_bar(_bar_ns())
    assert calls == [("cancel", "TEST")] and stub._exit_pending is True
    world.pending = False
    stub.on_position_closed(object())
    assert stub._exit_pending is False
    stub._quantity.assert_not_called()


def test_v3_restart_long_without_bracket_reference_gets_fill_stop():
    # After restart the rolling bracket reference is lost (None); the fill stop still protects.
    stub, calls, _ = _harness(side="long", avg=200.0, reference=None, signals=None)
    stub.on_bar(_bar_ns(low=191.0, high=201.0, close=195.0))
    assert calls == []  # rolling bracket inactive, fill stop (190) not reached
    stub.on_bar(_bar_ns(low=190.0, high=201.0, close=192.0))
    assert calls == [("cancel", "TEST"), ("close", "TEST", True)]
    assert stub._long_exit_reference is None
    stub._quantity.assert_not_called()


def test_v3_net_position_without_strategy_position_record_is_closed():
    stub, calls, _ = _harness(side="long", positions=[])
    stub.on_bar(_bar_ns())
    assert ("close", "TEST", True) in calls


def test_v3_shutdown_cancels_and_closes_reduce_only():
    stub, calls, _ = _harness(side="long")
    stub.on_stop()
    assert calls[:2] == [("cancel", "TEST"), ("close", "TEST", True)]


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"order_fraction": 0.1, "max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"fill_stop_loss_pct": 0.05},
    {"fill_stop_loss_pct": 100.0},
    {"stop_loss_pct": 0.05},
    {"take_profit_pct": 0.05},
])
def test_v3_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        EmaCrossoverTrendFollowing(_config(**overrides))


def test_v3_preset_loads_and_matches_manifest():
    preset, manifest = _preset_manifest_common("long_short")
    assert "notional_fraction" not in preset["strategy"]
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    for name in ("stop_loss_pct", "take_profit_pct", "fill_stop_loss_pct"):
        assert definitions[name]["constraints"]["minimum"] > 0


if __name__ == "__main__":
    unittest.main()

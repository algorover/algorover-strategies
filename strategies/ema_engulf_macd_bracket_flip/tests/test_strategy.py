import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema_engulf_macd_bracket_flip import (
    EmaEngulfMacdBracketFlip,
    EmaEngulfMacdBracketFlipConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = EmaEngulfMacdBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        self.assertEqual(config.ema_length, 200)
        self.assertTrue(config.use_macd_filter)

    def test_advance_numeric_path(self) -> None:
        strategy = EmaEngulfMacdBracketFlip(
            EmaEngulfMacdBracketFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
                ema_length=5,
                rsi_length=5,
                use_macd_filter=False,
            ),
        )
        signal_type = strategy.signal_bar_type
        macd_type = strategy.macd_bar_type
        price = 50000.0
        for index in range(30):
            macd_bar = Bar(
                bar_type=macd_type,
                open=Price.from_str(f"{price:.2f}"),
                high=Price.from_str(f"{price + 50:.2f}"),
                low=Price.from_str(f"{price - 50:.2f}"),
                close=Price.from_str(f"{price + index:.2f}"),
                volume=Quantity.from_str("1.0"),
                ts_event=index * 300_000_000_000,
                ts_init=index * 300_000_000_000,
            )
            strategy._advance_macd(macd_bar)
            bar = Bar(
                bar_type=signal_type,
                open=Price.from_str(f"{price:.2f}"),
                high=Price.from_str(f"{price + 300:.2f}"),
                low=Price.from_str(f"{price - 300:.2f}"),
                close=Price.from_str(f"{price + index * 10:.2f}"),
                volume=Quantity.from_str("10.0"),
                ts_event=index * 3_600_000_000_000,
                ts_init=index * 3_600_000_000_000,
            )
            strategy._advance(bar, trade=True)
            price += 20.0


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json
from pathlib import Path
from types import FunctionType as _FunctionType
from types import MethodType, SimpleNamespace
from unittest.mock import Mock as _Mock
from unittest.mock import patch

import pytest
from nautilus_trader.model.enums import OrderSide

from strategies.ema_engulf_macd_bracket_flip import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
V3_CLASS = strategy_module.EmaEngulfMacdBracketFlip
V3_CONFIG = strategy_module.EmaEngulfMacdBracketFlipConfig
SIZING = V3_CLASS._qty
SLUG = "ema-engulf-macd-bracket-flip"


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
        result = SIZING(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_v3_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    capital = _preset()["strategy"]["initial_capital"]
    fraction = _preset()["strategy"]["order_fraction"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    expected = capital * 1.0 * fraction / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG == _manifest()["slug"]


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_v3_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    order = cfg.initial_capital * cfg.max_equivalent_leverage
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    existing = max(order, cap - order + 1.0)
    if kind == "position":
        kwargs = {"gross": existing}
    elif kind == "reservation":
        kwargs = {"reserved": existing}
    assert _size(stub, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_v3_every_sizing_call_passes_explicit_exposure_snapshot():
    tree = _ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _v3_config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return V3_CONFIG(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5, "max_total_exposure_fraction": 0.4},
    {"max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"min_stop_pct": 0.00001},
    {"min_stop_pct": 1.0},
    {"trend_direction": "Sideways"},
])
def test_v3_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        V3_CLASS(_v3_config(**overrides))


def test_v3_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = V3_CLASS(_v3_config())
    manifest = _manifest()
    profile = manifest["execution_profile"]
    for block in [preset["backtest"], *preset["backtest"].get("venue_variants", {}).values()]:
        for venue in block["venues"].values():
            assert strategy.config.initial_capital == venue["starting_balance"]
            assert strategy.config.leverage == venue["default_leverage"]
    assert strategy.config.leverage == profile["default_leverage"] == profile["required_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    assert {d["value_type"] for d in definitions.values()} <= {"number", "integer", "boolean", "string"}
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["min_stop_pct"]["constraints"]["minimum"] > 0
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert manifest["taxonomy"]["directionality"] == "long_short"


# --- order-path harness ------------------------------------------------------------


def _v3_bar(*, low=100.0, high=101.0, close=100.5):
    return SimpleNamespace(
        bar_type="signal",
        low=SimpleNamespace(as_double=lambda: low),
        high=SimpleNamespace(as_double=lambda: high),
        close=SimpleNamespace(as_double=lambda: close),
    )


def _signals(long_sig=False, short_sig=False):
    return lambda bar, trade: (long_sig, short_sig, (90.0, 120.0), (110.0, 80.0))


def _harness(*, long=False, short=False, avg=100.0, open_orders=(), signals=None, **attrs):
    calls = []
    state = SimpleNamespace(long=long, short=short, positions=[], orders=list(open_orders))
    if long or short:
        state.positions.append(
            SimpleNamespace(quantity=1.0, is_long=long, is_short=short, avg_px_open=avg)
        )
    cfg = {**_preset()["strategy"], "instrument_id": "TEST", "bar_type": "signal"}
    stub = SimpleNamespace(
        config=SimpleNamespace(**cfg),
        id="S-1",
        signal_bar_type="signal",
        macd_bar_type="macd",
        instrument=SimpleNamespace(multiplier=1.0),
        portfolio=SimpleNamespace(
            is_net_long=lambda ident: state.long,
            is_net_short=lambda ident: state.short,
        ),
        cache=SimpleNamespace(
            orders_inflight=lambda **kw: [],
            orders_open=lambda **kw: list(state.orders),
            positions_open=lambda **kw: list(state.positions),
        ),
        order_factory=SimpleNamespace(market=lambda **kw: SimpleNamespace(kind="market", **kw)),
        submit_order=lambda order: calls.append(("submit", order)),
        cancel_all_orders=lambda ident: calls.append(("cancel_all", ident)),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", ident, reduce_only)),
        unsubscribe_bars=lambda bar_type: calls.append(("unsubscribe", bar_type)),
    )
    for name, value in vars(V3_CLASS).items():
        if isinstance(value, _FunctionType):
            setattr(stub, name, MethodType(value, stub))
    defaults = {"_stop_price": 0.0, "_take_profit_price": 0.0, "_exit_pending": False,
                "_pending_reversal": None, "_advance": signals or _signals()}
    for name, value in {**defaults, **attrs}.items():
        setattr(stub, name, value)
    setattr(stub, SIZING.__name__, _Mock(return_value=3.0))
    return stub, calls, state


def _submitted(calls):
    return [call[1] for call in calls if call[0] == "submit"]


def _flatten(state):
    state.long = state.short = False
    state.positions = []


def test_v3_flat_signal_sizes_one_opening_sets_bracket_and_pending_blocks():
    stub, calls, _ = _harness(signals=_signals(long_sig=True))
    stub.on_bar(_v3_bar(close=100.5))
    getattr(stub, SIZING.__name__).assert_called_once_with(100.5)
    submitted = _submitted(calls)
    assert len(submitted) == 1 and submitted[0].order_side == OrderSide.BUY
    assert (stub._stop_price, stub._take_profit_price) == (90.0, 120.0)
    stub2, calls2, _ = _harness(open_orders=[object()], signals=_signals(long_sig=True))
    stub2.on_bar(_v3_bar())
    getattr(stub2, SIZING.__name__).assert_not_called()
    assert calls2 == []


def test_v3_rejected_sizing_leaves_no_bracket():
    stub, calls, _ = _harness(signals=_signals(long_sig=True))
    getattr(stub, SIZING.__name__).return_value = None
    stub.on_bar(_v3_bar())
    assert _submitted(calls) == [] and stub._stop_price == 0.0


def test_v3_flip_closes_first_and_opens_only_when_flat():
    stub, calls, state = _harness(short=True, avg=100.0, signals=_signals(long_sig=True),
                                  _stop_price=105.0, _take_profit_price=90.0)
    stub.on_bar(_v3_bar(close=100.5))
    assert calls == [("close", "TEST", True)]
    getattr(stub, SIZING.__name__).assert_not_called()
    assert stub._pending_reversal == (OrderSide.BUY, 100.5, 90.0, 120.0)
    stub.on_order_canceled(object())
    getattr(stub, SIZING.__name__).assert_not_called()
    _flatten(state)
    state.orders = [object()]
    stub.on_position_closed(object())
    getattr(stub, SIZING.__name__).assert_not_called()
    state.orders = []
    stub.on_position_closed(object())
    getattr(stub, SIZING.__name__).assert_called_once_with(100.5)
    assert _submitted(calls)[-1].order_side == OrderSide.BUY
    assert (stub._stop_price, stub._take_profit_price) == (90.0, 120.0)
    assert stub._pending_reversal is None


def test_v3_stale_flip_is_dropped_on_next_bar():
    stub, calls, state = _harness(long=True, signals=_signals(short_sig=True),
                                  _stop_price=90.0, _take_profit_price=120.0)
    stub.on_bar(_v3_bar(close=100.5))
    assert stub._pending_reversal is not None
    stub._advance = _signals()
    stub.on_bar(_v3_bar(close=100.5))
    assert stub._pending_reversal is None
    _flatten(state)
    stub.on_position_closed(object())
    getattr(stub, SIZING.__name__).assert_not_called()


def test_v3_long_stop_touch_latches_reduce_only_close_and_blocks_same_bar_entry():
    stub, calls, state = _harness(long=True, _stop_price=90.0, _take_profit_price=120.0)
    stub.on_bar(_v3_bar(low=90.01, high=100.0))
    assert calls == []
    stub._advance = _signals(short_sig=True)
    stub.on_bar(_v3_bar(low=90.0, high=100.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert stub._exit_pending is True and stub._stop_price == 0.0
    _flatten(state)
    state.orders = [object()]
    calls.clear()
    stub._advance = _signals(long_sig=True)
    stub.on_bar(_v3_bar())
    assert calls == [("cancel_all", "TEST")] and stub._exit_pending is True
    getattr(stub, SIZING.__name__).assert_not_called()
    state.orders = []
    stub.on_bar(_v3_bar(close=100.5))
    assert stub._exit_pending is False
    getattr(stub, SIZING.__name__).assert_called_once_with(100.5)


def test_v3_bracket_hit_bar_never_opens_even_when_flat_after_close():
    stub, calls, state = _harness(short=True, signals=_signals(long_sig=True),
                                  _stop_price=110.0, _take_profit_price=80.0)
    state.orders = []
    # Close fills instantly: the portfolio is flat by the time the latch re-checks.
    stub.close_all_positions = lambda ident, reduce_only: (calls.append(("close", ident, reduce_only)),
                                                           _flatten(state))
    stub.on_bar(_v3_bar(low=100.0, high=110.0))
    assert ("close", "TEST", True) in calls
    getattr(stub, SIZING.__name__).assert_not_called()


def test_v3_restart_position_without_bracket_rebuilds_from_average_fill():
    stub, calls, _ = _harness(long=True, avg=200.0)
    pct = stub.config.min_stop_pct
    stub.on_bar(_v3_bar(low=200.0 * (1 - pct) + 0.01, high=200.5))
    assert calls == []
    assert stub._stop_price == pytest.approx(200.0 * (1 - pct))
    assert stub._take_profit_price == pytest.approx(200.0 * (1 + pct * stub.config.risk_reward_ratio))
    stub.on_bar(_v3_bar(low=200.0 * (1 - pct) - 0.001, high=200.5))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    getattr(stub, SIZING.__name__).assert_not_called()


def test_v3_restart_short_rebuilds_stop_above_average_fill():
    stub, calls, _ = _harness(short=True, avg=200.0)
    pct = stub.config.min_stop_pct
    stub.on_bar(_v3_bar(low=199.9, high=200.0 * (1 + pct) - 0.01))
    assert calls == [] and stub._stop_price == pytest.approx(200.0 * (1 + pct))
    stub.on_bar(_v3_bar(low=199.9, high=200.0 * (1 + pct) + 0.001))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]


def test_v3_shutdown_drops_flip_and_closes_reduce_only():
    stub, calls, _ = _harness(long=True)
    stub._pending_reversal = (OrderSide.SELL, 100.0, 110.0, 80.0)
    stub.on_stop()
    assert stub._pending_reversal is None
    assert ("cancel_all", "TEST") in calls and ("close", "TEST", True) in calls


if __name__ == "__main__":
    unittest.main()

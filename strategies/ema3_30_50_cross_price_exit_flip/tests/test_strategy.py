import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ema3_30_50_cross_price_exit_flip import (
    Ema33050CrossPriceExitFlip,
    Ema33050CrossPriceExitFlipConfig,
)


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 100:.2f}"),
        low=Price.from_str(f"{close - 100:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("10.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = Ema33050CrossPriceExitFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.strategy = Ema33050CrossPriceExitFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.filter_ema_length, 50)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        for index in range(130):
            close += 100.0
            result = self.strategy._advance(_bar(close, index), trade=index >= 100)
            if index >= 110 and result is not None:
                self.assertIn("buy", result)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json
from pathlib import Path
from types import FunctionType as _FunctionType
from unittest.mock import Mock as _Mock

from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

from strategies.ema3_30_50_cross_price_exit_flip import strategy as strategy_module

PACKAGE = Path(__file__).resolve().parents[1]
V3_CLASS = strategy_module.Ema33050CrossPriceExitFlip
V3_CONFIG = strategy_module.Ema33050CrossPriceExitFlipConfig
SIZING = V3_CLASS._qty
SLUG = "ema3-30-50-cross-price-exit-flip"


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
    # At least one live order, and enough that one more order breaches the cap.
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


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.5, "max_total_exposure_fraction": 0.4}, {"max_total_exposure_fraction": 1.5}, {"leverage": 0.5}, {"stop_loss_pct": 100.0}, {"fast_ema_length": 30}])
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
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


# --- order-path harness ------------------------------------------------------------


def _v3_bar(*, open_=100.0, low=100.0, high=110.0, close=105.0, volume=1.0):
    return SimpleNamespace(
        bar_type="signal",
        open=SimpleNamespace(as_double=lambda: open_),
        low=SimpleNamespace(as_double=lambda: low),
        high=SimpleNamespace(as_double=lambda: high),
        close=SimpleNamespace(as_double=lambda: close),
        volume=SimpleNamespace(as_double=lambda: volume),
    )


def _harness(*, long=False, short=False, avg=100.0, open_orders=(), attrs=None, **config):
    calls = []
    state = SimpleNamespace(long=long, short=short, positions=[], orders=list(open_orders))
    if long or short:
        state.positions.append(
            SimpleNamespace(quantity=1.0, is_long=long, is_short=short, avg_px_open=avg)
        )
    cfg = {**_preset()["strategy"], **config, "instrument_id": "TEST", "bar_type": "signal"}
    stub = SimpleNamespace(
        config=SimpleNamespace(**cfg),
        id="S-1",
        signal_bar_type="signal",
        instrument=SimpleNamespace(make_price=lambda value: value, multiplier=1.0),
        portfolio=SimpleNamespace(
            is_net_long=lambda ident: state.long,
            is_net_short=lambda ident: state.short,
        ),
        cache=SimpleNamespace(
            orders_inflight=lambda **kw: [],
            orders_open=lambda **kw: list(state.orders),
            positions_open=lambda **kw: list(state.positions),
        ),
        order_factory=SimpleNamespace(
            market=lambda **kw: SimpleNamespace(kind="market", client_order_id="E-1", **kw),
        ),
        submit_order=lambda order: calls.append(("submit", order)),
        cancel_order=lambda order: calls.append(("cancel_order", order)),
        cancel_all_orders=lambda ident: calls.append(("cancel_all", ident)),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", ident, reduce_only)),
        unsubscribe_bars=lambda bar_type: calls.append(("unsubscribe", bar_type)),
    )
    for name, value in vars(V3_CLASS).items():
        if isinstance(value, _FunctionType):
            setattr(stub, name, MethodType(value, stub))
    for name, value in (attrs or {}).items():
        setattr(stub, name, value)
    setattr(stub, SIZING.__name__, _Mock(return_value=3.0))
    return stub, calls, state


def _submitted(calls):
    return [call[1] for call in calls if call[0] == "submit"]


def _flatten(state):
    state.long = state.short = False
    state.positions = []


def _signals(buy=False, sell=False, exit_long=False, exit_short=False):
    result = {"buy": buy, "sell": sell, "exit_long": exit_long, "exit_short": exit_short}
    return {
        "_advance": lambda *args, **kwargs: result,
        "_exit_pending": False,
        "_pending_reversal": None,
        "_buy_price": None,
    }


def test_v3_flip_closes_first_and_opens_only_when_flat():
    stub, calls, state = _harness(short=True, avg=104.0, attrs=_signals(buy=True))
    stub.on_bar(_v3_bar(high=106.0, close=105.0))
    assert calls == [("close", "TEST", True)]
    getattr(stub, SIZING.__name__).assert_not_called()
    assert stub._pending_reversal == (OrderSide.BUY, 105.0)
    _flatten(state)
    state.orders = [object()]
    stub.on_position_closed(object())
    getattr(stub, SIZING.__name__).assert_not_called()
    state.orders = []
    stub.on_position_closed(object())
    getattr(stub, SIZING.__name__).assert_called_once_with(105.0)
    assert _submitted(calls)[-1].order_side == OrderSide.BUY


def test_v3_exit_then_same_bar_entry_waits_for_flat():
    stub, calls, state = _harness(long=True, attrs=_signals(exit_long=True, sell=True))
    stub.on_bar(_v3_bar(close=95.0))
    assert calls == [("close", "TEST", True)]
    getattr(stub, SIZING.__name__).assert_not_called()
    assert stub._pending_reversal == (OrderSide.SELL, 95.0)
    _flatten(state)
    stub.on_position_closed(object())
    getattr(stub, SIZING.__name__).assert_called_once_with(95.0)


def test_v3_signal_exit_alone_closes_reduce_only():
    stub, calls, _ = _harness(short=True, avg=100.0, attrs=_signals(exit_short=True))
    stub.on_bar(_v3_bar(high=101.0))
    assert calls == [("close", "TEST", True)]
    assert stub._pending_reversal is None
    getattr(stub, SIZING.__name__).assert_not_called()


def test_v3_stop_latches_until_flat_and_short_near_miss():
    stub, calls, state = _harness(long=True, avg=100.0, attrs=_signals(buy=True))
    pct = stub.config.stop_loss_pct
    stub.on_bar(_v3_bar(low=100.0 - pct))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    assert stub._exit_pending is True
    _flatten(state)
    calls.clear()
    stub.on_bar(_v3_bar())
    assert stub._exit_pending is False and _submitted(calls) == []
    short, short_calls, _ = _harness(short=True, avg=100.0, attrs=_signals())
    short.on_bar(_v3_bar(high=100.0 + pct - 0.01))
    assert short_calls == []
    short.on_bar(_v3_bar(high=100.0 + pct))
    assert short_calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    getattr(stub, SIZING.__name__).assert_not_called()


def test_v3_flat_signal_sizes_one_opening_and_pending_blocks():
    stub, calls, _ = _harness(attrs=_signals(sell=True))
    stub.on_bar(_v3_bar(close=105.0))
    getattr(stub, SIZING.__name__).assert_called_once_with(105.0)
    assert [o.order_side for o in _submitted(calls)] == [OrderSide.SELL]
    stub2, calls2, _ = _harness(open_orders=[object()], attrs=_signals(buy=True))
    stub2.on_bar(_v3_bar())
    getattr(stub2, SIZING.__name__).assert_not_called()
    assert calls2 == []


def test_v3_shutdown_drops_pending_flip_and_closes_reduce_only():
    stub, calls, _ = _harness(long=True, attrs=_signals())
    stub._pending_reversal = (OrderSide.SELL, 100.0)
    stub.on_stop()
    assert stub._pending_reversal is None
    assert ("cancel_all", "TEST") in calls and ("close", "TEST", True) in calls



def test_v3_restart_position_without_state_is_protected_by_fill_stop():
    """A position found after a restart has no strategy state; the stop derives from avg_px_open."""
    stub, calls, _ = _harness(short=True, avg=200.0, attrs=_signals())
    pct = stub.config.stop_loss_pct
    stub.on_bar(_v3_bar(low=200.0, high=200.0 * (100.0 + pct) / 100.0))
    assert calls == [("cancel_all", "TEST"), ("close", "TEST", True)]
    getattr(stub, SIZING.__name__).assert_not_called()


if __name__ == "__main__":
    unittest.main()

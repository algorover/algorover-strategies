import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.order_flow_delta_imbalance_bracket_flip import (
    OrderFlowDeltaImbalanceBracketFlip,
    OrderFlowDeltaImbalanceBracketFlipConfig,
)


def _bar(
    bar_type: BarType,
    open_px: float,
    high: float,
    low: float,
    close: float,
    volume: float,
    ts: int,
) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_px:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str(f"{volume:.4f}"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.config = OrderFlowDeltaImbalanceBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            lookback=10,
            stacked_imbalance_bars=1,
            delta_threshold=1.0,
        )
        self.strategy = OrderFlowDeltaImbalanceBracketFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.imbalance_ratio, 3.0)

    def test_advance_numeric_path(self) -> None:
        close = 50000.0
        for index in range(25):
            drift = 100.0 if index % 2 == 0 else -80.0
            close += drift
            open_px = close - drift * 0.5
            bar = _bar(
                self.bar_type,
                open_px=open_px,
                high=close + 200.0,
                low=close - 200.0,
                close=close,
                volume=1000.0 + index * 50.0,
                ts=index,
            )
            self.strategy._advance(bar, trade=False)
            if index >= 20:
                self.assertGreater(len(self.strategy._volumes), 0)


# --- Strategy Refactor V3 contract -------------------------------------------------
import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId  # noqa: E402

from strategies.order_flow_delta_imbalance_bracket_flip import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
CLS = OrderFlowDeltaImbalanceBracketFlip
SLUG = "order-flow-delta-imbalance-bracket-flip"
V3_INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
V3_BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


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
        result = CLS._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    cfg = _preset()["strategy"]
    assert one == pytest.approx(cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(2 * cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0), abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG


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


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return OrderFlowDeltaImbalanceBracketFlipConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {'order_fraction': 0.5},
    {'max_total_exposure_fraction': 1.5},
    {'leverage': 0.5},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        CLS(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = CLS(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}




def _plain_config():
    cfg = _config()
    values = {name: getattr(cfg, name) for name in cfg.__struct_fields__}
    values["instrument_id"] = V3_INSTRUMENT
    return SimpleNamespace(**values)


ARMED_LONG = {'_stop_price': 95.0, '_take_profit_price': 110.0}
ARMED_SHORT = {'_stop_price': 105.0, '_take_profit_price': 90.0}


def _bar_stub(*, long=False, short=False, pending=False, signals=(False, False), armed=None,
              open_positions=None, extra=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=100.0)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=V3_BAR, instrument=object(),
        config=_plain_config(),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None, _stop_price=0.0, _take_profit_price=0.0,
        _advance=lambda *args, **kwargs: signals,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for key, value in {**(armed or {}), **(extra or {})}.items():
        setattr(stub, key, value)
    for name in ('_exit_hit', '_latch_exit', '_is_flat', '_strategy_position', '_clear_exit_state', '_clear_brackets'):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    value = lambda v: SimpleNamespace(as_double=lambda: v)
    return SimpleNamespace(bar_type=V3_BAR, high=value(high), low=value(low), close=value(close),
                           open=value(close), volume=value(1.0), ts_event=0)


LONG_SIG, SHORT_SIG = (True, False), (False, True)
QUIET_BAR = (101.0, 99.0, 100.5)


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signals=LONG_SIG, armed=ARMED_SHORT)
    CLS.on_bar(stub, _market_bar(*QUIET_BAR))
    assert calls == [("close", V3_INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 100.5)
    state["positions"] = []
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 100.5)
    assert stub._deferred_entry is None


def test_deferred_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(long=True, signals=SHORT_SIG, armed=ARMED_LONG)
    CLS.on_bar(stub, _market_bar(*QUIET_BAR))
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(long=True, signals=SHORT_SIG, armed=ARMED_LONG)
    CLS.on_bar(stub2, _market_bar(*QUIET_BAR))
    state2["positions"] = []
    stub2._has_pending = lambda: True
    CLS.on_position_closed(stub2, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_long_stop_cancels_and_closes_reduce_only_without_reversal():
    stub, calls, _ = _bar_stub(long=True, signals=SHORT_SIG, armed=ARMED_LONG)
    CLS.on_bar(stub, _market_bar(101.0, ARMED_LONG["_stop_price"], 100.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_short_stop_cancels_and_closes_reduce_only():
    stub, calls, _ = _bar_stub(short=True, armed=ARMED_SHORT)
    CLS.on_bar(stub, _market_bar(ARMED_SHORT["_stop_price"] - 0.01, 99.0, 100.0))
    assert calls == []
    CLS.on_bar(stub, _market_bar(ARMED_SHORT["_stop_price"], 99.0, 100.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_restart_position_without_armed_bracket_is_closed():
    stub, calls, _ = _bar_stub(long=True, signals=LONG_SIG)
    CLS.on_bar(stub, _market_bar(*QUIET_BAR))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restart_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, armed=ARMED_LONG, open_positions=[])
    CLS.on_bar(stub, _market_bar(*QUIET_BAR))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signals=LONG_SIG)
    stub._exit_pending = True
    CLS.on_bar(stub, _market_bar(*QUIET_BAR))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    CLS.on_bar(stub, _market_bar(*QUIET_BAR))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.5)


def test_same_side_signal_does_not_add():
    stub, calls, _ = _bar_stub(long=True, signals=LONG_SIG, armed=ARMED_LONG)
    CLS.on_bar(stub, _market_bar(*QUIET_BAR))
    assert calls == []


def test_entry_arms_percent_bracket_from_signal_close():
    submitted = []
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id=V3_INSTRUMENT, stop_loss_pct=0.5, take_profit_pct=1.0),
        _qty=lambda price: 1.0,
        order_factory=SimpleNamespace(market=lambda **kw: kw), submit_order=submitted.append,
        _stop_price=0.0, _take_profit_price=0.0,
    )
    stub._set_brackets = MethodType(CLS._set_brackets, stub)
    CLS._enter(stub, OrderSide.SELL, 100.0)
    assert submitted and "reduce_only" not in submitted[0]
    assert (stub._stop_price, stub._take_profit_price) == pytest.approx((100.5, 99.0))


def test_rejected_entry_leaves_bracket_unarmed():
    stub = SimpleNamespace(config=SimpleNamespace(instrument_id=V3_INSTRUMENT), _qty=lambda price: None,
                           _stop_price=0.0, _take_profit_price=0.0)
    CLS._enter(stub, OrderSide.BUY, 100.0)
    assert stub._stop_price == 0.0


if __name__ == "__main__":
    unittest.main()

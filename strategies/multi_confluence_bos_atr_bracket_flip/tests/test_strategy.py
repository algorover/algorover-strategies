import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.multi_confluence_bos_atr_bracket_flip import (
    MultiConfluenceBosAtrBracketFlip,
    MultiConfluenceBosAtrBracketFlipConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = MultiConfluenceBosAtrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = MultiConfluenceBosAtrBracketFlip(config)
        self.assertEqual(strategy.config.atr_multiplier, 1.5)

    def test_advance_synthetic_bars(self):
        config = MultiConfluenceBosAtrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("ETHUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
            atr_length=5,
            fvg_length=3,
            ob_length=3,
            sweep_length=3,
        )
        strategy = MultiConfluenceBosAtrBracketFlip(config)
        bar_type = config.bar_type
        for i in range(30):
            price = 2000.0 + i * 5.0
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{price - 2:.2f}"),
                high=Price.from_str(f"{price + 8:.2f}"),
                low=Price.from_str(f"{price - 8:.2f}"),
                close=Price.from_str(f"{price:.2f}"),
                volume=Quantity.from_str("100"),
                ts_event=i + 1,
                ts_init=i + 1,
            )
            strategy._advance(bar, trade=False)
        result = strategy._advance(bar, trade=True)
        self.assertIsNotNone(result)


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

from strategies.multi_confluence_bos_atr_bracket_flip import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
CLS = MultiConfluenceBosAtrBracketFlip
SLUG = "multi-confluence-bos-atr-bracket-flip"
V3_INSTRUMENT = "BTCUSDT-PERP.BINANCE"
V3_BAR = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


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
    return MultiConfluenceBosAtrBracketFlipConfig(**cfg)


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


ARMED_LONG = {'_stop_price': 95.0, '_take_profit_price': 110.0, '_entry_price': 100.0, '_partial_taken': False}
ARMED_SHORT = {'_stop_price': 105.0, '_take_profit_price': 90.0, '_entry_price': 100.0, '_partial_taken': False}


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
    stub._htf1_bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL")
    stub._starting_balance = 100000.0
    stub._partial_taken = False
    stub._entry_price = 0.0
    stub._peak_equity = 100000.0
    stub._equity = lambda: 100000.0
    stub._partial_close = lambda pct: calls.append(("partial", pct))
    for key, value in {**(armed or {}), **(extra or {})}.items():
        setattr(stub, key, value)
    for name in ('_stop_hit', '_account_exit_hit', '_take_partial', '_latch_exit', '_is_flat', '_strategy_position', '_clear_exit_state'):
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


def test_one_r_partial_is_reduce_only_half_and_moves_stop_to_entry():
    stub, calls, _ = _bar_stub(long=True, armed=ARMED_LONG)
    CLS.on_bar(stub, _market_bar(110.0, 100.5, 105.0))
    assert calls == [("partial", 50.0)]
    assert stub._stop_price == 100.0 and stub._partial_taken is True
    CLS.on_bar(stub, _market_bar(104.0, 100.0, 101.0))
    assert calls[-2:] == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_partial_close_uses_actual_position_reduce_only():
    submitted = []
    stub = SimpleNamespace(
        id="S-1", config=SimpleNamespace(instrument_id=V3_INSTRUMENT),
        cache=SimpleNamespace(positions_open=lambda **kw: [SimpleNamespace(quantity=3.0, is_long=False)]),
        instrument=SimpleNamespace(make_qty=lambda raw, round_down: SimpleNamespace(as_double=lambda: raw, raw=raw)),
        order_factory=SimpleNamespace(market=lambda **kw: kw), submit_order=submitted.append,
    )
    CLS._partial_close(stub, 50.0)
    assert submitted[0]["reduce_only"] is True and submitted[0]["order_side"] == OrderSide.BUY
    assert submitted[0]["quantity"].raw == 1.5


def test_account_profit_goal_closes_position_through_latch():
    stub, calls, _ = _bar_stub(long=True, signals=LONG_SIG, armed=ARMED_LONG)
    stub._equity = lambda: 100000.0 + stub.config.profit_goal_usd
    CLS.on_bar(stub, _market_bar(*QUIET_BAR))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_entry_arms_atr_stop_from_signal_close():
    submitted = []
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id=V3_INSTRUMENT, atr_multiplier=1.5, debug_mode=False),
        _qty=lambda price: 1.0, _atr=SimpleNamespace(value=2.0),
        order_factory=SimpleNamespace(market=lambda **kw: kw), submit_order=submitted.append,
    )
    CLS._enter(stub, OrderSide.BUY, 100.0)
    assert submitted and "reduce_only" not in submitted[0]
    assert (stub._stop_price, stub._take_profit_price, stub._entry_price) == (97.0, 103.0, 100.0)


if __name__ == "__main__":
    unittest.main()

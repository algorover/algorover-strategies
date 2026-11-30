import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.madrid_ribbon_rsi_pct_bracket_flip import (
    MadridRibbonRsiPctBracketFlip,
    MadridRibbonRsiPctBracketFlipConfig,
)


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = MadridRibbonRsiPctBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = MadridRibbonRsiPctBracketFlip(config)
        self.assertEqual(strategy.config.green_threshold, 13)

    def test_advance_numeric_path(self) -> None:
        config = MadridRibbonRsiPctBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            warmup_days=120,
        )
        strategy = MadridRibbonRsiPctBracketFlip(config)
        bar_type = config.bar_type
        bar_count = min(3000, int(config.warmup_days) * 1)
        close = 50000.0
        for index in range(bar_count):
            close += 10.0 if index % 5 else -5.0
            bar = Bar(
                bar_type=bar_type,
                open=Price.from_str(f"{close - 20:.2f}"),
                high=Price.from_str(f"{close + 50:.2f}"),
                low=Price.from_str(f"{close - 50:.2f}"),
                close=Price.from_str(f"{close:.2f}"),
                volume=Quantity.from_str("100"),
                ts_event=index + 1,
                ts_init=index + 1,
            )
            strategy._advance(bar, trade=False)
        self.assertIsNotNone(strategy._rsi.value)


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

from strategies.madrid_ribbon_rsi_pct_bracket_flip import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
CLS = strategy_module.MadridRibbonRsiPctBracketFlip
SLUG = "madrid-ribbon-rsi-pct-bracket-flip"
V3_INSTRUMENT = "BTCUSDT-PERP.BINANCE"
V3_BAR = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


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
    return strategy_module.MadridRibbonRsiPctBracketFlipConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {'order_fraction': 0.5},
    {'max_total_exposure_fraction': 1.5},
    {'leverage': 0.5},
    {'long_stop_loss_pct': 0.05},
    {'short_stop_loss_pct': 100.0},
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
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["long_stop_loss_pct"]["constraints"]["minimum"] > 0
    assert definitions["short_stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}




STOP_FRAC = 0.01
TP_FRAC = 0.005
LONG_SIG, SHORT_SIG, NO_SIG = {"long_entry": True, "short_entry": False}, {"long_entry": False, "short_entry": True}, {"long_entry": False, "short_entry": False}
BOUND = ("_exit_due", "_avg_entry", "_latch_exit", "_is_flat", "_open_or_defer",
         "_arm_bracket", "_clear_bracket", "_bracket_hit")


def _bar_stub(*, long=False, short=False, pending=False, signals=NO_SIG,
              avg_px_open=200.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=V3_BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=V3_INSTRUMENT, long_stop_loss_pct=1.0, short_stop_loss_pct=1.0, long_take_profit_pct=0.5, short_take_profit_pct=0.5),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None, _bracket_side=None,
        _entry_price=0.0, _take_profit_price=0.0, _stop_price=0.0, _is_long_entry=True,
        _advance=lambda *args, **kwargs: signals,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in BOUND:
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    value = lambda v: SimpleNamespace(as_double=lambda: v)
    return SimpleNamespace(bar_type=V3_BAR, high=value(high), low=value(low), close=value(close),
                           open=value(close), volume=value(1.0), ts_event=0)


HALF = min(STOP_FRAC, TP_FRAC) * 0.5
QUIET = (200.0 * (1 + HALF), 200.0 * (1 - HALF), 200.0)


def test_reversal_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signals=LONG_SIG)
    stub._arm_bracket(200.0, long=False)
    CLS.on_bar(stub, _market_bar(*QUIET))
    assert calls == [("close", V3_INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 200.0)
    assert stub._bracket_side is None
    state["positions"] = []
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 200.0)
    assert stub._deferred_entry is None


def test_deferred_reversal_not_opened_while_still_exposed_or_pending():
    stub, calls, _ = _bar_stub(long=True, signals=SHORT_SIG)
    stub._arm_bracket(200.0, long=True)
    CLS.on_bar(stub, _market_bar(*QUIET))
    CLS.on_position_closed(stub, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(long=True, signals=SHORT_SIG)
    stub2._arm_bracket(200.0, long=True)
    CLS.on_bar(stub2, _market_bar(*QUIET))
    state2["positions"] = []
    stub2._has_pending = lambda: True
    CLS.on_position_closed(stub2, SimpleNamespace(instrument_id=V3_INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_bracket_stop_cancels_and_closes_reduce_only_without_reversal():
    stub, calls, _ = _bar_stub(long=True, signals=SHORT_SIG)
    stub._arm_bracket(200.0, long=True)
    CLS.on_bar(stub, _market_bar(200.0, 200.0 * (1 - STOP_FRAC) * 0.999, 199.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None


def test_short_bracket_stop_uses_high():
    stub, calls, _ = _bar_stub(short=True)
    stub._arm_bracket(200.0, long=False)
    CLS.on_bar(stub, _market_bar(200.0 * (1 + STOP_FRAC) * 0.999, 200.0 * (1 - HALF), 200.0))
    assert calls == []
    CLS.on_bar(stub, _market_bar(200.0 * (1 + STOP_FRAC) * 1.001, 200.0 * (1 - HALF), 200.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_restart_position_bracket_rebuilt_from_avg_px_open():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=200.0)
    assert stub._bracket_side is None
    CLS.on_bar(stub, _market_bar(*QUIET))
    assert calls == [] and stub._bracket_side == OrderSide.BUY
    CLS.on_bar(stub, _market_bar(200.0, 200.0 * (1 - STOP_FRAC) * 0.999, 199.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_restart_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    CLS.on_bar(stub, _market_bar(*QUIET))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signals=LONG_SIG)
    stub._exit_pending = True
    CLS.on_bar(stub, _market_bar(*QUIET))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    CLS.on_bar(stub, _market_bar(*QUIET))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 200.0)


def test_same_side_signal_does_not_add():
    stub, calls, _ = _bar_stub(long=True, signals=LONG_SIG)
    stub._arm_bracket(200.0, long=True)
    CLS.on_bar(stub, _market_bar(*QUIET))
    assert calls == []


def test_flat_entry_arms_bracket_only_after_approved_submit():
    stub = SimpleNamespace(config=SimpleNamespace(instrument_id=V3_INSTRUMENT, long_stop_loss_pct=1.0, short_stop_loss_pct=1.0, long_take_profit_pct=0.5, short_take_profit_pct=0.5),
                           _bracket_side=None, _entry_price=0.0, _take_profit_price=0.0, _stop_price=0.0, _is_long_entry=True,
                           submitted=[], _qty=lambda price: None)
    for name in ("_arm_bracket", "_clear_bracket"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    stub.order_factory = SimpleNamespace(market=lambda **kw: kw)
    stub.submit_order = stub.submitted.append
    CLS._enter(stub, OrderSide.BUY, 200.0)
    assert stub.submitted == [] and stub._bracket_side is None
    stub._qty = lambda price: 1.0
    CLS._enter(stub, OrderSide.SELL, 200.0)
    assert len(stub.submitted) == 1 and stub._bracket_side == OrderSide.SELL


if __name__ == "__main__":
    unittest.main()

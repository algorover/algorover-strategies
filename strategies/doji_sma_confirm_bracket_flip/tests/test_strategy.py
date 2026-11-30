import ast
import json
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.doji_sma_confirm_bracket_flip import (
    DojiSmaConfirmBracketFlip,
    DojiSmaConfirmBracketFlipConfig,
)
from strategies.doji_sma_confirm_bracket_flip import strategy as strategy_module
from nautilus_trader.model.enums import OrderSide

PACKAGE = Path(__file__).resolve().parents[1]

BAR_TYPE = BarType.from_str("ETHUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")


def _bar(open_: float, close: float, index: int) -> Bar:
    ts = (index + 1) * 86_400_000_000_000
    return Bar(
        bar_type=BAR_TYPE,
        open=Price.from_str(f"{open_:.2f}"),
        high=Price.from_str(f"{max(open_, close) + 1:.2f}"),
        low=Price.from_str(f"{min(open_, close) - 1:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("10.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = DojiSmaConfirmBracketFlipConfig(
            instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        self.assertEqual(DojiSmaConfirmBracketFlip(config).config.doji_threshold, 0.3)

    def test_advance_smoke(self):
        strategy = DojiSmaConfirmBracketFlip(
            DojiSmaConfirmBracketFlipConfig(
                instrument_id=InstrumentId.from_str("ETHUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
                sma_period=10,
            ),
        )
        for i in range(30):
            base = 3000.0 + i
            strategy._advance(_bar(base, base + 0.01, i), trade=False)


# --- Strategy Refactor V3 contract -------------------------------------------------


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
        result = DojiSmaConfirmBracketFlip._qty(stub, 100.0)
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
    assert one == pytest.approx(100000.0 * 1.0 * 0.3 / (100.0 * 2.0))
    assert two == pytest.approx(2 * one)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "doji-sma-confirm-bracket-flip"
    assert event["context"]["current_gross_exposure"] == 0.0


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    if kind == "position":
        kwargs = {"gross": cfg.initial_capital * cfg.max_equivalent_leverage}
    elif kind == "reservation":
        kwargs = {"reserved": cfg.initial_capital * cfg.max_equivalent_leverage}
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
    assert "balance_total" not in names and "account_for_venue" not in names


def _bar_stub(*, long=False, short=False, pending=False, signals=None, stop=0.0, tp=0.0):
    calls = []
    stub = SimpleNamespace(
        signal_bar_type=BAR_TYPE, instrument=object(),
        config=SimpleNamespace(instrument_id="ETHUSDT-PERP.BINANCE", stop_loss_pct=0.5,
                               risk_reward_ratio=2.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        _stop_price=stop, _take_profit_price=tp, _exit_pending=False,
        _advance=lambda bar, trade: signals,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_bracket_hit", "_latch_exit", "_clear_brackets"):
        setattr(stub, name, MethodType(getattr(DojiSmaConfirmBracketFlip, name), stub))
    return stub, calls


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR_TYPE, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_stop_breach_cancels_and_closes_reduce_only_without_entry():
    stub, calls = _bar_stub(long=True, stop=99.5, tp=101.0, signals=(True, True, False, True))
    DojiSmaConfirmBracketFlip.on_bar(stub, _market_bar(100.2, 99.0, 99.4))
    assert calls == [("cancel", "ETHUSDT-PERP.BINANCE"), ("close", "ETHUSDT-PERP.BINANCE", True)]
    assert stub._exit_pending is True


def test_position_without_known_brackets_is_closed():
    stub, calls = _bar_stub(short=True, signals=(False, False, False, False))
    DojiSmaConfirmBracketFlip.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", "ETHUSDT-PERP.BINANCE", True) in calls


def test_opposite_doji_signal_closes_but_never_opens_while_position_open():
    stub, calls = _bar_stub(short=True, stop=101.0, tp=98.0, signals=(True, True, False, True))
    DojiSmaConfirmBracketFlip.on_bar(stub, _market_bar(100.5, 99.5, 100.0))
    assert ("close", "ETHUSDT-PERP.BINANCE", True) in calls
    assert not [c for c in calls if c[0] == "enter"]


def test_exit_latch_holds_until_flat_without_pending_then_allows_entry():
    stub, calls = _bar_stub(pending=True, signals=(True, True, False, True))
    stub._exit_pending = True
    DojiSmaConfirmBracketFlip.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    DojiSmaConfirmBracketFlip.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False
    assert calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_rejected_sizing_leaves_no_brackets_and_no_order():
    submitted = []
    stub = SimpleNamespace(
        config=SimpleNamespace(stop_loss_pct=0.5, risk_reward_ratio=2.0),
        _qty=lambda price: None, submit_order=submitted.append,
        _stop_price=0.0, _take_profit_price=0.0,
    )
    DojiSmaConfirmBracketFlip._enter(stub, OrderSide.BUY, 100.0)
    assert not submitted and stub._stop_price == 0.0


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return DojiSmaConfirmBracketFlipConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"stop_loss_pct": 0.001},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        DojiSmaConfirmBracketFlip(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = DojiSmaConfirmBracketFlip(_config())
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


if __name__ == "__main__":
    unittest.main()

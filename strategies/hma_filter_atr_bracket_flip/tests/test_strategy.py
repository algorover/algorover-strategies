import unittest
import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.hma_filter_atr_bracket_flip import HmaFilterAtrBracketFlip, HmaFilterAtrBracketFlipConfig


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        self.config = HmaFilterAtrBracketFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            signal_hma_length=10,
            filter_hma_length=20,
        )
        self.strategy = HmaFilterAtrBracketFlip(self.config)

    def test_config_constructs(self) -> None:
        self.assertEqual(self.config.stop_loss_factor, 2.0)

    def test_advance_numeric_path(self) -> None:
        price = 50000.0
        for index in range(80):
            price += 100.0 if index % 4 == 0 else -50.0
            bar = Bar(
                bar_type=self.bar_type,
                open=Price.from_str(f"{price - 20:.1f}"),
                high=Price.from_str(f"{price + 40:.1f}"),
                low=Price.from_str(f"{price - 40:.1f}"),
                close=Price.from_str(f"{price:.1f}"),
                volume=Quantity.from_str("1.0"),
                ts_event=index + 1,
                ts_init=index + 1,
            )
            result = self.strategy._advance(bar, trade=False)
            if index < 20:
                self.assertIsNone(result)

from strategies.hma_filter_atr_bracket_flip import strategy as strategy_module  # noqa: E402


# --- Strategy Refactor V3 contract -------------------------------------------------

PACKAGE = Path(__file__).resolve().parents[1]
CLS = HmaFilterAtrBracketFlip
SLUG = "hma-filter-atr-bracket-flip"
V3_INSTRUMENT = "SOLUSDT-PERP.BINANCE"
V3_BAR = BarType.from_str("SOLUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")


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
    assert two == pytest.approx(2 * one, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == SLUG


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
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return HmaFilterAtrBracketFlipConfig(**cfg)


@pytest.mark.parametrize("overrides", [{"order_fraction": 0.5}, {"max_total_exposure_fraction": 1.5, "order_fraction": 1.2}, {"stop_loss_factor": 0.001}])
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
    for name in ("stop_loss_factor",):
        assert definitions[name]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


def _bar_stub(*, long=False, short=False, pending=False, signals=None, atr_ready=True,
              avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=V3_BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=V3_INSTRUMENT, stop_loss_factor=2.0,
                               take_profit_factor=3.0, allow_long=True, allow_short=True),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _stop_price=0.0, _take_profit_price=0.0,
        _atr=SimpleNamespace(initialized=atr_ready, value=1.0),
        _advance=lambda bar, trade: signals,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price, atr: calls.append(("enter", side, price, atr)),
    )
    for name in ("_bracket_hit", "_set_brackets", "_clear_brackets", "_latch_exit", "_average_fill"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    value = lambda v: SimpleNamespace(as_double=lambda: v)
    return SimpleNamespace(bar_type=V3_BAR, high=value(high), low=value(low), close=value(close))


LONG = {"enter_long": True, "enter_short": False, "atr": 1.0}


def test_entry_only_from_flat_and_never_adds():
    stub, calls, _ = _bar_stub(signals=LONG)
    CLS.on_bar(stub, _market_bar(100.5, 99.5, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0, 1.0)]
    stub2, calls2, _ = _bar_stub(short=True, signals=LONG)
    stub2._set_brackets(entry=100.0, long=False, atr=1.0)
    CLS.on_bar(stub2, _market_bar(100.5, 99.5, 100.0))
    assert calls2 == []


def test_stop_hit_cancels_and_closes_reduce_only_without_entry():
    stub, calls, _ = _bar_stub(long=True, signals=LONG)
    stub._set_brackets(entry=100.0, long=True, atr=1.0)
    CLS.on_bar(stub, _market_bar(100.5, 98.0, 99.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restart_rebuilds_brackets_from_average_fill_and_current_atr():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    CLS.on_bar(stub, _market_bar(100.5, 98.01, 100.0))
    assert calls == []
    assert stub._stop_price == pytest.approx(98.0) and stub._take_profit_price == pytest.approx(103.0)
    stub2, calls2, _ = _bar_stub(short=True, avg_px_open=100.0)
    CLS.on_bar(stub2, _market_bar(100.5, 99.5, 100.0))
    assert stub2._stop_price == pytest.approx(102.0)


def test_restart_without_ready_atr_or_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, atr_ready=False)
    CLS.on_bar(stub, _market_bar(100.5, 99.5, 100.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    stub2, calls2, _ = _bar_stub(long=True, open_positions=[])
    CLS.on_bar(stub2, _market_bar(100.5, 99.5, 100.0))
    assert calls2 == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signals=LONG)
    stub._exit_pending = True
    CLS.on_bar(stub, _market_bar(100.5, 99.5, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    CLS.on_bar(stub, _market_bar(100.5, 99.5, 100.0))
    assert stub._exit_pending is False and calls[-1][:2] == ("enter", OrderSide.BUY)


def test_enter_arms_brackets_only_after_submitted_order():
    submitted = []
    stub = SimpleNamespace(
        config=SimpleNamespace(instrument_id=V3_INSTRUMENT, stop_loss_factor=2.0, take_profit_factor=3.0),
        _qty=lambda price: 1.0, submit_order=submitted.append,
        order_factory=SimpleNamespace(market=lambda **kw: kw), _stop_price=0.0, _take_profit_price=0.0,
    )
    stub._set_brackets = MethodType(CLS._set_brackets, stub)
    CLS._enter(stub, OrderSide.SELL, 100.0, 1.0)
    assert submitted and stub._stop_price == pytest.approx(102.0)
    stub._qty = lambda price: None
    stub._stop_price = 0.0
    CLS._enter(stub, OrderSide.BUY, 100.0, 1.0)
    assert len(submitted) == 1 and stub._stop_price == 0.0


if __name__ == "__main__":
    unittest.main()

import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.macd_div_rsi_bb_bottom_long import (
    MacdDivRsiBbBottomLong,
    MacdDivRsiBbBottomLongConfig,
)


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close + 2:.2f}"),
        high=Price.from_str(f"{close + 8:.2f}"),
        low=Price.from_str(f"{close - 8:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(1000),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = MacdDivRsiBbBottomLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = MacdDivRsiBbBottomLong(config)
        self.assertEqual(strategy.config.ema_length, 99)
        self.assertAlmostEqual(strategy.config.rsi_oversold, 31.1)

    def test_advance_synthetic_bars(self) -> None:
        config = MacdDivRsiBbBottomLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = MacdDivRsiBbBottomLong(config)
        for i in range(110):
            strategy._advance(_bar(50000.0 - i * 10.0, i), trade=False)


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

from strategies.macd_div_rsi_bb_bottom_long import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
CLS = strategy_module.MacdDivRsiBbBottomLong
SLUG = "macd-div-rsi-bb-bottom-long"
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
    return strategy_module.MacdDivRsiBbBottomLongConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {'order_fraction': 0.5},
    {'max_total_exposure_fraction': 1.5},
    {'stop_loss_pct': 0.05},
    {'stop_loss_pct': 100.0},
    {'leverage': 0.5},
    {'fast_length': 40},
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
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}




def _bar_stub(*, long=False, short=False, pending=False, buy=False, avg_px_open=100.0,
              record=True, entry_price=None):
    calls = []
    held = long or short
    state = {"positions": [SimpleNamespace(avg_px_open=avg_px_open)] if held and record else []}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=V3_BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=V3_INSTRUMENT, take_profit_pct=10.0, stop_loss_pct=2.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _entry_price=entry_price,
        _advance=lambda *args, **kwargs: buy,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda price: calls.append(("enter", price)),
    )
    for name in ("_avg_entry", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, state


def _market_bar(close, low=None):
    value = lambda v: SimpleNamespace(as_double=lambda: v)
    return SimpleNamespace(bar_type=V3_BAR, high=value(close), low=value(close if low is None else low),
                           close=value(close), open=value(close), volume=value(1.0))


EXIT = [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_buy_signal_enters_long_when_flat():
    stub, calls, _ = _bar_stub(buy=True)
    CLS.on_bar(stub, _market_bar(100.0))
    assert calls == [("enter", 100.0)] and stub._entry_price == 100.0


def test_stop_from_buy_price_closes_reduce_only_and_latches():
    stub, calls, _ = _bar_stub(long=True, entry_price=100.0, avg_px_open=100.0)
    CLS.on_bar(stub, _market_bar(98.01))
    assert calls == []
    CLS.on_bar(stub, _market_bar(98.0))
    assert calls == EXIT and stub._exit_pending is True and stub._entry_price is None


def test_reanchored_buy_price_cannot_widen_loss_beyond_average_fill():
    stub, calls, _ = _bar_stub(long=True, buy=True, entry_price=100.0, avg_px_open=100.0)
    CLS.on_bar(stub, _market_bar(97.9))
    assert calls == EXIT


def test_take_profit_closes_through_latch():
    stub, calls, _ = _bar_stub(long=True, entry_price=100.0)
    CLS.on_bar(stub, _market_bar(110.01))
    assert calls == EXIT


def test_restart_rebuilds_buy_price_from_avg_px_open():
    stub, calls, _ = _bar_stub(long=True, entry_price=None, avg_px_open=200.0)
    CLS.on_bar(stub, _market_bar(197.0))
    assert calls == [] and stub._entry_price == 200.0
    stub2, calls2, _ = _bar_stub(long=True, entry_price=None, avg_px_open=200.0)
    CLS.on_bar(stub2, _market_bar(196.0))
    assert calls2 == EXIT


def test_restart_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, record=False)
    CLS.on_bar(stub, _market_bar(100.0))
    assert calls == EXIT and stub._exit_pending is True


def test_unexpected_short_is_closed_not_held():
    stub, calls, _ = _bar_stub(short=True, buy=True)
    CLS.on_bar(stub, _market_bar(100.0))
    assert calls == EXIT


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, buy=True)
    stub._exit_pending = True
    CLS.on_bar(stub, _market_bar(100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    CLS.on_bar(stub, _market_bar(100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", 100.0)


def test_held_long_does_not_add():
    stub, calls, _ = _bar_stub(long=True, buy=True, entry_price=100.0)
    CLS.on_bar(stub, _market_bar(100.0))
    assert calls == []


if __name__ == "__main__":
    unittest.main()

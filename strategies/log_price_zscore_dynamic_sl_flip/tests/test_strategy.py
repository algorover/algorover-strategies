import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.log_price_zscore_dynamic_sl_flip import (
    LogPriceZscoreDynamicSlFlip,
    LogPriceZscoreDynamicSlFlipConfig,
)


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 100:.2f}"),
        low=Price.from_str(f"{close - 100:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(100),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = LogPriceZscoreDynamicSlFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = LogPriceZscoreDynamicSlFlip(config)
        self.assertEqual(getattr(strategy.config, "window"), 7)

    def test_advance_synthetic_bars(self):
        config = LogPriceZscoreDynamicSlFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        strategy = LogPriceZscoreDynamicSlFlip(config)
        price = 50000.0
        for i in range(30):
            price *= 1.0 + (i % 5 - 2) * 0.002
            strategy._advance(_bar(price, i + 1), trade=False)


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

from strategies.log_price_zscore_dynamic_sl_flip import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
CLS = LogPriceZscoreDynamicSlFlip
SLUG = "log-price-zscore-dynamic-sl-flip"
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
    return LogPriceZscoreDynamicSlFlipConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {'order_fraction': 0.5},
    {'max_total_exposure_fraction': 1.5, 'order_fraction': 1.2},
    {'leverage': 0.5},
    {'z_stop_loss_long': 0.0},
    {'z_stop_loss_short': -1.0},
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
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}




def _bar_stub(*, long=False, short=False, pending=False, position="none", state=(0.0, 0.0, 0.1, 100.0),
              entry_std=0.1, stop=0.0):
    calls = []
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=V3_BAR, instrument=object(),
        config=SimpleNamespace(instrument_id=V3_INSTRUMENT, z_entry_long=-1.825, z_entry_short=1.825,
                               z_stop_loss_long=-2.125, z_stop_loss_short=2.125),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        _exit_pending=False, _position=position, _entry_std=entry_std, _stop_loss_price=stop,
        _advance=lambda bar, trade: state,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    stub._latch_exit = MethodType(CLS._latch_exit, stub)
    return stub, calls


def _market_bar(close):
    value = lambda v: SimpleNamespace(as_double=lambda: v)
    return SimpleNamespace(bar_type=V3_BAR, high=value(close), low=value(close), close=value(close))


def test_flat_long_signal_enters_through_sizing_path():
    stub, calls = _bar_stub(state=(-2.0, 4.6, 0.01, 200.0))
    CLS.on_bar(stub, _market_bar(100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)] and stub._position == "long"


def test_short_signal_while_long_orphan_closes_without_reversal():
    # Net long without recorded Z-score state (restart): closed via the latch, no short entry.
    stub, calls = _bar_stub(long=True, position="none", state=(2.0, 4.6, 0.01, 100.0))
    CLS.on_bar(stub, _market_bar(100.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True
    assert not [c for c in calls if c[0] == "enter"]


def test_dynamic_stop_closes_reduce_only_and_latches():
    stub, calls = _bar_stub(long=True, position="long", state=(-3.0, 4.7, 0.1, 110.0), stop=95.0)
    CLS.on_bar(stub, _market_bar(90.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._position == "none" and stub._exit_pending is True


def test_take_profit_short_closes_reduce_only():
    stub, calls = _bar_stub(short=True, position="short", state=(0.0, 4.5, 0.1, 95.0), stop=130.0)
    CLS.on_bar(stub, _market_bar(94.0))
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls = _bar_stub(pending=True, state=(-2.0, 4.6, 0.01, 200.0))
    stub._exit_pending = True
    CLS.on_bar(stub, _market_bar(100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    CLS.on_bar(stub, _market_bar(100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def test_held_position_does_not_add():
    stub, calls = _bar_stub(long=True, position="long", state=(-2.0, 4.7, 0.01, 110.0), stop=50.0)
    CLS.on_bar(stub, _market_bar(100.0))
    assert calls == []


if __name__ == "__main__":
    unittest.main()

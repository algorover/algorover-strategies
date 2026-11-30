import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.order_block_momentum_flip import (
    OrderBlockMomentumFlip,
    OrderBlockMomentumFlipConfig,
)


def _bar(bar_type: BarType, open_px: float, close: float, index: int) -> Bar:
    ts = index * 3_600_000_000_000
    high = max(open_px, close) + 20.0
    low = min(open_px, close) - 20.0
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_px:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1.0"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = OrderBlockMomentumFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = OrderBlockMomentumFlip(config)
        self.assertEqual(strategy.config.ob_periods, 5)

    def test_advance_synthetic_bars(self) -> None:
        bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
        config = OrderBlockMomentumFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=bar_type,
            ob_periods=3,
        )
        strategy = OrderBlockMomentumFlip(config)
        price = 50000.0
        for index in range(30):
            if index == 6:
                open_px, close = price + 100.0, price - 100.0
            elif index > 6:
                open_px, close = price, price + 50.0
            else:
                open_px, close = price, price - 10.0
            strategy._advance(_bar(bar_type, open_px, close, index), trade=False)
            price = close


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.order_block_momentum_flip import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "BTCUSDT-PERP.BINANCE"
Cls = strategy_module.OrderBlockMomentumFlip
CfgCls = strategy_module.OrderBlockMomentumFlipConfig


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *args, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = Cls._qty(stub, 100.0, *args)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=2.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=2.0))
    _event(capsys)
    assert one == pytest.approx(100000.0 * 1.0 * 0.3 / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(100000.0 * 2.0 * 0.3 / (100.0 * 2.0), abs=0.01)
    assert two > one
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "order-block-momentum-flip"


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
    return CfgCls(**cfg)


@pytest.mark.parametrize("overrides", [{"max_total_exposure_fraction": 0.2}, {"max_total_exposure_fraction": 1.2}, {"stop_loss_pct": 100.0}, {"stop_loss_pct": 0.05}])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Cls(_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Cls(_config())
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is True
    # Legacy account-balance notional_fraction 0.30 at the original venue leverage 1.
    notional = strategy.config.initial_capital * strategy.config.leverage * strategy.config.order_fraction
    assert notional == pytest.approx(30000.0)
    assert notional >= 100.0  # venue minimum notional
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    for name in ("stop_loss_pct",):
        assert definitions[name]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


def _flip_stub(*, flat=True, pending=False, positions=None, **extra):
    calls = []
    st = {"flat": flat, "pending": pending, "positions": positions or []}
    cfg = {**_preset()["strategy"], "instrument_id": INSTRUMENT, **extra}
    stub = SimpleNamespace(
        id="S-1", config=SimpleNamespace(**cfg), instrument=object(),
        _exit_pending=False, _deferred_entry=None,
        portfolio=SimpleNamespace(is_flat=lambda i: st["flat"]),
        cache=SimpleNamespace(positions_open=lambda **kw: st["positions"]),
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_entry_order=lambda side, price: calls.append(("enter", side, price)) or True,
    )
    stub._has_pending = lambda: st["pending"]
    stub._has_pending_orders = stub._has_pending
    for name in ("_latch_exit", "on_position_closed"):
        setattr(stub, name, MethodType(getattr(Cls, name), stub))
    return stub, calls, st


def _pbar(high, low, close=None):
    close = low if close is None else close
    return SimpleNamespace(
        high=SimpleNamespace(as_double=lambda: high),
        low=SimpleNamespace(as_double=lambda: low),
        close=SimpleNamespace(as_double=lambda: close),
    )


def test_latch_exit_closes_reduce_only_until_flat_without_entry():
    stub, calls, st = _flip_stub(flat=False)
    stub._deferred_entry = (OrderSide.BUY, 100.0)
    stub._latch_exit()
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True and stub._deferred_entry is None
    st.update(flat=True, pending=True)
    stub._latch_exit()
    assert stub._exit_pending is True
    st["pending"] = False
    stub._latch_exit()
    assert stub._exit_pending is False
    assert not [c for c in calls if c[0] == "enter"]


def test_deferred_reversal_opens_only_when_flat_with_nothing_pending():
    event = SimpleNamespace(instrument_id=INSTRUMENT)
    stub, calls, st = _flip_stub(flat=False)
    stub._deferred_entry = (OrderSide.SELL, 100.0)
    stub.on_position_closed(event)
    assert calls == [] and stub._deferred_entry is None  # old side still open: no opening
    stub._deferred_entry = (OrderSide.SELL, 100.0)
    st.update(flat=True, pending=True)
    stub.on_position_closed(event)
    assert calls == []
    stub._deferred_entry = (OrderSide.SELL, 100.0)
    st["pending"] = False
    stub._exit_pending = True
    stub.on_position_closed(event)
    assert calls == []  # a latched risk exit never re-opens
    stub._deferred_entry = (OrderSide.SELL, 100.0)
    stub._exit_pending = False
    stub.on_position_closed(event)
    assert calls == [("enter", OrderSide.SELL, 100.0)]



def _ob_stub(*, long=False, short=False, pending=False, pnl=None, signals=(False, False, False, False)):
    positions = [] if pnl is None else [SimpleNamespace(unrealized_pnl=lambda px: SimpleNamespace(as_double=lambda: pnl))]
    stub, calls, st = _flip_stub(flat=not (long or short), pending=pending, positions=positions)
    stub.portfolio.is_net_long = lambda i: long
    stub.portfolio.is_net_short = lambda i: short
    stub.signal_bar_type = "BT"
    stub.instrument = SimpleNamespace(make_price=lambda value: value)
    stub._advance = lambda bar, trade: signals
    for name in ("_reverse", "_apply_ob_entry", "_loss_exit_required", "_open_profit_ratio"):
        setattr(stub, name, MethodType(getattr(Cls, name), stub))
    bar = _pbar(101.0, 99.0, 100.0)
    bar.bar_type = "BT"
    return stub, calls, bar


def test_open_loss_ratio_uses_initial_capital_and_latches_exit():
    loss = -_preset()["strategy"]["initial_capital"] * _preset()["strategy"]["stop_loss_pct"] / 100.0
    stub, calls, bar = _ob_stub(long=True, pnl=loss + 1.0, signals=(False, True, False, False))
    stub._apply_ob_entry = lambda *a, **k: calls.append("entry")
    Cls.on_bar(stub, bar)
    assert ("cancel", INSTRUMENT) not in calls
    stub, calls, bar = _ob_stub(long=True, pnl=loss, signals=(False, True, True, True))
    Cls.on_bar(stub, bar)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restart_position_without_strategy_record_is_closed():
    stub, calls, bar = _ob_stub(short=True, pnl=None)
    Cls.on_bar(stub, bar)
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_take_profit_closes_reduce_only_without_latch():
    stub, calls, bar = _ob_stub(long=True, pnl=5000.0, signals=(False, False, True, True))
    Cls.on_bar(stub, bar)
    assert calls == [("close", INSTRUMENT, True)] and stub._exit_pending is False


def test_opposite_block_reverses_close_first_and_flat_block_enters():
    stub, calls, bar = _ob_stub(long=True, pnl=0.0, signals=(False, True, False, False))
    Cls.on_bar(stub, bar)
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.SELL, 100.0)
    stub, calls, bar = _ob_stub(signals=(True, False, False, False))
    Cls.on_bar(stub, bar)
    assert calls == [("enter", OrderSide.BUY, 100.0)]
    stub, calls, bar = _ob_stub(long=True, pnl=0.0, signals=(True, False, False, False))
    Cls.on_bar(stub, bar)
    assert calls == []  # no same-side add

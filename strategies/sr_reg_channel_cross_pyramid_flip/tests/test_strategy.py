import unittest
from datetime import datetime, timezone

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.sr_reg_channel_cross_pyramid_flip import (
    SrRegChannelCrossPyramidFlip,
    SrRegChannelCrossPyramidFlipConfig,
)

BAR_TYPE = BarType.from_str("BTCUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL")


def _bar(close: float, index: int) -> Bar:
    ts = int(datetime(2020, 1, 1, tzinfo=timezone.utc).timestamp() * 1_000_000_000)
    ts += index * 1_800_000_000_000
    px = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=BAR_TYPE,
        open=px,
        high=Price.from_str(f"{close + 50:.2f}"),
        low=Price.from_str(f"{close - 50:.2f}"),
        close=px,
        volume=Quantity.from_str("10.000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self):
        config = SrRegChannelCrossPyramidFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BAR_TYPE,
        )
        self.assertEqual(SrRegChannelCrossPyramidFlip(config).config.reg_length, 14)

    def test_advance_smoke(self):
        strategy = SrRegChannelCrossPyramidFlip(
            SrRegChannelCrossPyramidFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=BAR_TYPE,
                highest_long=30,
            ),
        )
        for i in range(4320):
            strategy._advance(_bar(50000.0 + (i % 40) * 10.0, i), trade=False)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest

PACKAGE = Path(__file__).resolve().parents[1]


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


def _size(stub, *, equity=None, gross=0.0, reserved=0.0, **kwargs):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = getattr(STRATEGY_CLASS, SIZING_METHOD)(stub, 100.0, **kwargs)
    assert reader.call_count == 1
    assert reader.call_args.args == (stub.portfolio, stub.cache, [stub.config.instrument_id])
    assert reader.call_args.kwargs["fallback_price"] == 100.0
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
    assert float(one) == pytest.approx(cfg["initial_capital"] * cfg["order_fraction"] / 200.0, abs=0.01)
    assert float(two) == pytest.approx(2 * float(one), abs=0.02)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == _manifest()["slug"]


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
    return CONFIG_CLASS(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = STRATEGY_CLASS(_config())
    venue = next(iter(preset["backtest"]["venues"].values()))
    manifest = _manifest()
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime" and definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.sr_reg_channel_cross_pyramid_flip import strategy as strategy_module  # noqa: E402

STRATEGY_CLASS = SrRegChannelCrossPyramidFlip
CONFIG_CLASS = SrRegChannelCrossPyramidFlipConfig
SIZING_METHOD = "_qty"
INSTRUMENT = "BTCUSDT-PERP.BINANCE"
S = SrRegChannelCrossPyramidFlip


class _Qty(float):
    def as_double(self):
        return float(self)


def _enter_stub(*, long=False, short=False, legs=0, net=0.0, sized=0.02):
    submitted = []
    stub = SimpleNamespace(
        _legs=legs, instrument=SimpleNamespace(multiplier=1, min_quantity=0.001,
                                               make_qty=lambda raw, round_down: _Qty(int(raw * 1000) / 1000)),
        config=SimpleNamespace(instrument_id=INSTRUMENT, entry_units=1, max_pyramid_legs=50,
                               initial_capital=100000.0, leverage=1.0, order_fraction=0.000639246),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short,
                                  net_position=lambda i: net),
        _qty=lambda price, units: sized,
        order_factory=SimpleNamespace(market=lambda **kw: kw),
        submit_order=submitted.append,
    )
    stub._trim_quantity = MethodType(S._trim_quantity, stub)
    return stub, submitted


def test_last_allowed_pyramid_leg_succeeds_and_next_is_rejected():
    stub, submitted = _enter_stub(long=True, legs=49)
    S._enter(stub, OrderSide.BUY, 60000.0)
    assert len(submitted) == 1 and submitted[0]["reduce_only"] is False and stub._legs == 50
    S._enter(stub, OrderSide.BUY, 60000.0)
    assert len(submitted) == 1 and stub._legs == 50


def test_opening_leg_rejected_by_sizing_is_not_counted():
    stub, submitted = _enter_stub(sized=None)
    S._enter(stub, OrderSide.SELL, 60000.0)
    assert submitted == [] and stub._legs == 0


def test_opposite_signal_trims_one_leg_reduce_only_capped_at_position():
    stub, submitted = _enter_stub(long=True, legs=3, net=0.003)
    S._enter(stub, OrderSide.SELL, 60000.0)
    assert submitted[0]["reduce_only"] is True and submitted[0]["order_side"] == OrderSide.SELL
    assert float(submitted[0]["quantity"]) == pytest.approx(0.001)
    small, small_submitted = _enter_stub(short=True, legs=3, net=-0.0005)
    small.instrument.make_qty = lambda raw, round_down: _Qty(raw)
    S._enter(small, OrderSide.BUY, 60000.0)
    assert small_submitted[0]["reduce_only"] is True
    assert float(small_submitted[0]["quantity"]) == pytest.approx(0.0005)


def _bar_stub(*, long=False, short=False, pending=False, signals=(False, False),
              avg_px_open=100.0, open_positions=None):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    holder = {"positions": positions if open_positions is None else open_positions}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR_TYPE, instrument=object(), _legs=5, _exit_pending=False,
        config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=10.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: holder["positions"]),
        _advance=lambda bar, trade: signals,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(S, name), stub))
    return stub, calls, holder


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR_TYPE, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_signal_routes_to_single_enter_and_conflicts_do_nothing():
    stub, calls, _ = _bar_stub(signals=(True, False))
    S.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.BUY, 100.0)]
    stub, calls, _ = _bar_stub(signals=(True, True))
    S.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == []


def test_stop_loss_latches_reduce_only_close_without_entry():
    stub, calls, _ = _bar_stub(long=True, signals=(True, False), avg_px_open=100.0)
    S.on_bar(stub, _market_bar(101.0, 90.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_short_stop_boundary_uses_actual_average_entry():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0)
    S.on_bar(stub, _market_bar(109.99, 99.0, 105.0))
    assert calls == []
    S.on_bar(stub, _market_bar(110.0, 99.0, 105.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_restart_position_without_strategy_record_is_closed_by_latch():
    stub, calls, _ = _bar_stub(short=True, open_positions=[])
    S.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signals=(False, True))
    stub._exit_pending = True
    S.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    S.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and stub._legs == 0
    assert calls[-1] == ("enter", OrderSide.SELL, 100.0)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.001},
    {"max_pyramid_legs": 61},
    {"entry_units": 51},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        S(_config(**overrides))

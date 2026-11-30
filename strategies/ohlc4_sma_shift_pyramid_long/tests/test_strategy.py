import json
import math
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ohlc4_sma_shift_pyramid_long import (
    Ohlc4SmaShiftPyramidLong,
    Ohlc4SmaShiftPyramidLongConfig,
)


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 50:.1f}"),
        high=Price.from_str(f"{close + 100:.1f}"),
        low=Price.from_str(f"{close - 100:.1f}"),
        close=Price.from_str(f"{close:.1f}"),
        volume=Quantity.from_str("120.5"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = Ohlc4SmaShiftPyramidLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(config.ma_length, 3)

    def test_indicator_path_warms(self) -> None:
        config = Ohlc4SmaShiftPyramidLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            ma_length=3,
        )
        strategy = Ohlc4SmaShiftPyramidLong(config)
        for i in range(12):
            bar = _bar(50000.0 + math.sin(i / 2.0) * 500.0, i + 1)
            result = strategy._advance(bar, trade=i >= 2)
            if i < 2:
                self.assertIsNone(result)
            else:
                self.assertIsInstance(result, float)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.ohlc4_sma_shift_pyramid_long import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
Cls = strategy_module.Ohlc4SmaShiftPyramidLong
CfgCls = strategy_module.Ohlc4SmaShiftPyramidLongConfig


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
    assert event["strategy_slug"] == "ohlc4-sma-shift-pyramid-long"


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


@pytest.mark.parametrize("overrides", [{"max_total_exposure_fraction": 0.2}, {"max_total_exposure_fraction": 1.2}, {"stop_loss_pct": 100.0}, {"stop_loss_pct": 0.05}, {"long_shift_1_pct": 0.0, "long_shift_2_pct": 0.0, "long_shift_3_pct": 0.0}])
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
    assert profile["shorting_required"] is False
    # Legacy account-balance notional_fraction 0.30 (whole ladder) at the original venue leverage 1.
    notional = strategy.config.initial_capital * strategy.config.leverage * strategy.config.order_fraction
    assert notional == pytest.approx(30000.0)
    assert notional >= 5.0  # venue minimum notional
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


def test_stop_loss_hit_uses_scaled_boundaries():
    hit = strategy_module.stop_loss_hit
    assert hit(1, 100.0, 101.0, 90.0, 10.0)
    assert not hit(1, 100.0, 101.0, 90.01, 10.0)
    assert hit(1, None, 101.0, 99.0, 10.0)


def test_same_bar_legs_split_the_budget_and_count_earlier_legs_exactly_once(capsys):
    stub = _sizing_stub()
    cfg = stub.config
    leg = cfg.initial_capital * cfg.leverage * cfg.order_fraction / 3.0
    prior = (("O-1", leg), ("O-2", leg))
    snapshot = SimpleNamespace(current_equity=cfg.initial_capital, current_gross_exposure=0.0,
                               reserved_open_order_exposure=0.0)
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        quantity = Cls._qty(stub, 100.0, 1.0 / 3.0, prior)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0, exclude_order_ids=("O-1", "O-2"))
    assert float(quantity) == pytest.approx(leg / 200.0, abs=0.01)
    assert _event(capsys)["context"]["reserved_open_order_exposure"] == pytest.approx(2.0 * leg)
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    assert _size(stub, 1.0 / 3.0, gross=cap - leg + 1.0) is None  # a leg beyond the envelope is rejected
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def _grid_stub(*, long=False, pending=False, avg=100.0, positions=None, quantities=(1.0, 1.0, 1.0)):
    calls = []
    st = {"long": long, "pending": pending,
          "positions": ([SimpleNamespace(avg_px_open=avg)] if long else []) if positions is None else positions}
    qty = list(quantities)
    cfg = {**_preset()["strategy"], "instrument_id": INSTRUMENT}
    stub = SimpleNamespace(
        id="S-1", config=SimpleNamespace(**cfg), signal_bar_type="BT", _exit_pending=False,
        _long_levels=[-4.0, -5.0, -6.0], _long_filled=0,
        instrument=SimpleNamespace(price_increment=0.0, multiplier=1.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: st["long"], is_flat=lambda i: not st["long"]),
        cache=SimpleNamespace(positions_open=lambda **kw: st["positions"]),
        _advance=lambda bar, trade: 100.0,
        _has_pending=lambda: st["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price, mult, legs: calls.append(("leg", round(mult, 6), len(legs))) or legs.append(("O", price)) or True,
    )
    for name in ("_latch_exit", "_stop_required"):
        setattr(stub, name, MethodType(getattr(Cls, name), stub))
    return stub, calls, st


def _gbar(high, low, close):
    return SimpleNamespace(bar_type="BT", high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_touched_levels_open_legs_from_flat_with_same_bar_reservation():
    stub, calls, st = _grid_stub()
    Cls.on_bar(stub, _gbar(99.0, 94.5, 96.0))  # touches -4% and -5%, not -6%
    assert calls == [("leg", round(1 / 3, 6), 0), ("leg", round(1 / 3, 6), 1)]
    st.update(long=True, positions=[SimpleNamespace(avg_px_open=96.0)])
    Cls.on_bar(stub, _gbar(99.0, 93.0, 96.0))
    assert len(calls) == 2  # no further legs once long


def test_stop_touch_latches_reduce_only_exit_until_flat():
    stub, calls, st = _grid_stub(long=True, avg=100.0)
    Cls.on_bar(stub, _gbar(99.0, 90.01, 95.0))
    assert calls == []
    Cls.on_bar(stub, _gbar(99.0, 90.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    st.update(long=False, positions=[], pending=True)
    Cls.on_bar(stub, _gbar(99.0, 90.0, 95.0))
    assert stub._exit_pending is True
    st["pending"] = False
    Cls.on_bar(stub, _gbar(99.0, 90.0, 95.0))
    assert stub._exit_pending is False and not [c for c in calls if c[0] == "leg"]


def test_restart_position_stop_rebuilt_from_avg_px_open_or_closed():
    stub, calls, _ = _grid_stub(long=True, positions=[])
    Cls.on_bar(stub, _gbar(99.0, 98.0, 98.5))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    stub, calls, _ = _grid_stub(long=True, avg=200.0)
    Cls.on_bar(stub, _gbar(99.0, 98.0, 98.5))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]

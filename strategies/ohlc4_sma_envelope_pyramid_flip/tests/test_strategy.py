import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.ohlc4_sma_envelope_pyramid_flip import (
    Ohlc4SmaEnvelopePyramidFlip,
    Ohlc4SmaEnvelopePyramidFlipConfig,
)


def _bar(close: float, ts: int) -> Bar:
    bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close:.2f}"),
        high=Price.from_str(f"{close + 2:.2f}"),
        low=Price.from_str(f"{close - 2:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_int(1000),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = Ohlc4SmaEnvelopePyramidFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = Ohlc4SmaEnvelopePyramidFlip(config)
        self.assertEqual(strategy.config.ma_length, 3)

    def test_advance_synthetic_bars(self) -> None:
        config = Ohlc4SmaEnvelopePyramidFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-HOUR-LAST-EXTERNAL"),
        )
        strategy = Ohlc4SmaEnvelopePyramidFlip(config)
        for i in range(10):
            strategy._advance(_bar(100.0 + i * 0.5, i), trade=False)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.ohlc4_sma_envelope_pyramid_flip import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "SOLUSDT-PERP.BINANCE"
Cls = strategy_module.Ohlc4SmaEnvelopePyramidFlip
CfgCls = strategy_module.Ohlc4SmaEnvelopePyramidFlipConfig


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
    assert event["strategy_slug"] == "ohlc4-sma-envelope-pyramid-flip"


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
    # Legacy account-balance notional_fraction 0.30 (one side's ladder) at the original venue leverage 1.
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
    assert hit(1, 100.0, 101.0, 85.0, 15.0)
    assert not hit(1, 100.0, 101.0, 85.01, 15.0)
    assert hit(-1, 100.0, 115.0, 99.0, 15.0)
    assert hit(-1, None, 101.0, 99.0, 15.0)


def test_last_allowed_leg_succeeds_and_next_leg_is_rejected(capsys):
    stub = _sizing_stub()
    cfg = stub.config
    leg = cfg.initial_capital * cfg.leverage * cfg.order_fraction / 3.0
    assert float(_size(stub, 1.0 / 3.0, gross=2.0 * leg)) == pytest.approx(leg / 200.0, abs=0.01)
    assert _event(capsys)["event"] == "order_sizing.approved"
    cap = cfg.initial_capital * cfg.max_equivalent_leverage
    assert _size(stub, 1.0 / 3.0, gross=cap - leg + 1.0) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def test_same_bar_legs_are_excluded_from_the_snapshot_and_counted_once(capsys):
    stub = _sizing_stub()
    cfg = stub.config
    leg = cfg.initial_capital * cfg.leverage * cfg.order_fraction / 3.0
    snapshot = SimpleNamespace(current_equity=cfg.initial_capital, current_gross_exposure=0.0,
                               reserved_open_order_exposure=0.0)
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        assert Cls._qty(stub, 100.0, 1.0 / 3.0, (("O-1", leg), ("O-2", leg))) is not None
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0, exclude_order_ids=("O-1", "O-2"))
    assert _event(capsys)["context"]["reserved_open_order_exposure"] == pytest.approx(2.0 * leg)


def _grid_stub(*, long=False, short=False, pending=False, avg=100.0, positions=None, lf=0, sf=0):
    calls = []
    st = {"long": long, "short": short, "pending": pending,
          "positions": ([SimpleNamespace(avg_px_open=avg)] if (long or short) else []) if positions is None else positions}
    cfg = {**_preset()["strategy"], "instrument_id": INSTRUMENT}
    stub = SimpleNamespace(
        id="S-1", config=SimpleNamespace(**cfg), signal_bar_type="BT", _exit_pending=False,
        _long_levels=[-4.0, -7.0, -10.0], _short_levels=[4.0, 7.0, 10.0], _long_filled=lf, _short_filled=sf,
        instrument=SimpleNamespace(multiplier=1.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: st["long"], is_net_short=lambda i: st["short"],
                                  is_flat=lambda i: not (st["long"] or st["short"])),
        cache=SimpleNamespace(positions_open=lambda **kw: st["positions"]),
        _advance=lambda bar, trade: 100.0,
        _has_pending=lambda: st["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price, mult, legs: calls.append(("leg", side, len(legs))) or legs.append(("O", price)) or True,
    )
    for name in ("_latch_exit", "_risk_exit_required"):
        setattr(stub, name, MethodType(getattr(Cls, name), stub))
    return stub, calls, st


def _gbar(high, low, close):
    return SimpleNamespace(bar_type="BT", high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_levels_fill_once_per_position_and_same_bar_legs_are_reserved():
    stub, calls, st = _grid_stub()
    Cls.on_bar(stub, _gbar(99.0, 92.5, 95.0))  # touches -4% and -7%
    assert calls == [("leg", OrderSide.BUY, 0), ("leg", OrderSide.BUY, 1)]
    assert stub._long_filled == 2
    st.update(long=True, positions=[SimpleNamespace(avg_px_open=95.0)])
    Cls.on_bar(stub, _gbar(99.0, 89.0, 92.0))  # deeper level adds the third leg only
    assert calls[-1] == ("leg", OrderSide.BUY, 0) and len(calls) == 3 and stub._long_filled == 3
    Cls.on_bar(stub, _gbar(99.0, 85.0, 90.0))
    assert len(calls) == 3  # every level already used


def test_stop_touch_latches_exit_and_restart_without_legs_is_closed():
    stub, calls, _ = _grid_stub(short=True, avg=100.0, sf=1)
    Cls.on_bar(stub, _gbar(115.0, 99.0, 99.5))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)] and stub._exit_pending is True
    stub, calls, _ = _grid_stub(long=True, avg=100.0, lf=0)
    Cls.on_bar(stub, _gbar(99.0, 98.0, 98.5))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    stub, calls, _ = _grid_stub(long=True, positions=[], lf=2)
    Cls.on_bar(stub, _gbar(99.0, 98.0, 98.5))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_ma_cross_closes_reduce_only():
    stub, calls, _ = _grid_stub(long=True, avg=95.0, lf=1, pending=True)
    Cls.on_bar(stub, _gbar(100.5, 97.0, 99.0))
    assert calls == [("close", INSTRUMENT, True)]

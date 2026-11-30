import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.dual_fast_rsi_body_filter_flip import (
    DualFastRsiBodyFilterFlip,
    DualFastRsiBodyFilterFlipConfig,
)


def _bar(bar_type: BarType, close: float, ts: int) -> Bar:
    open_px = close + 0.4 if ts % 2 else close - 0.4
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_px:.2f}"),
        high=Price.from_str(f"{max(open_px, close) + 0.5:.2f}"),
        low=Price.from_str(f"{min(open_px, close) - 0.5:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("100.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL")
        self.strategy = DualFastRsiBodyFilterFlip(
            DualFastRsiBodyFilterFlipConfig(
                instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
                bar_type=self.bar_type,
            ),
        )

    def test_config_constructs(self) -> None:
        self.assertEqual(self.strategy.config.rsi1_period, 7)
        self.assertEqual(self.strategy.config.rsi2_period, 14)
        self.assertEqual(self.strategy.config.order_fraction, 0.3)

    def test_advance_numeric_path(self) -> None:
        close = 100.0
        for index in range(30):
            close -= 0.3
            self.strategy._advance(_bar(self.bar_type, close, index), trade=False)
        self.assertTrue(self.strategy._rsi1.initialized)
        self.assertTrue(self.strategy._rsi2.initialized)
        self.assertGreaterEqual(len(self.strategy._body_window), 10)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402

from strategies.dual_fast_rsi_body_filter_flip import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
BAR = BarType.from_str("HYPEUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL")


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())


def _sizing_stub(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0, multiplier=1.0):
    snapshot = SimpleNamespace(
        current_equity=equity or stub.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(strategy_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = DualFastRsiBodyFilterFlip._qty(stub, 100.0, multiplier)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


def _assert_exposure_rejection(event):
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=5.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=5.0))
    _event(capsys)
    assert one == pytest.approx(100000.0 * 1.0 * 0.3 / (100.0 * 2.0), abs=0.01)
    assert two == pytest.approx(2 * one, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "dual-fast-rsi-body-filter-flip"


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_sizing_rejects_excess_exposure(kind, capsys):
    stub = _sizing_stub()
    cfg = stub.config
    if kind == "position":
        kwargs = {"gross": cfg.initial_capital * cfg.max_equivalent_leverage}
    elif kind == "reservation":
        kwargs = {"reserved": cfg.initial_capital * cfg.max_equivalent_leverage}
    assert _size(stub, **kwargs) is None
    _assert_exposure_rejection(_event(capsys))


def test_max_martingale_multiplier_fits_and_next_doubling_is_rejected(capsys):
    # Martingale-enabled config at the static invariant boundary: 0.09 * 2**2 = 0.36.
    stub = _sizing_stub(use_martingale=True, order_fraction=0.09)
    # Explicit hard cap isolates the boundary from the recommended preset.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    top = 2 ** stub.config.martingale_max_doublings
    assert stub.config.order_fraction * top <= stub.config.max_total_exposure_fraction
    quantity = _size(stub, multiplier=float(top))
    assert quantity == pytest.approx(100000.0 * 0.09 * top / 200.0, abs=0.01)
    assert _event(capsys)["event"] == "order_sizing.approved"
    assert _size(stub, multiplier=float(top * 2)) is None
    _assert_exposure_rejection(_event(capsys))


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


def _bar_stub(*, long=False, short=False, pending=False, signals=(False, False, False),
              avg_px_open=100.0, open_positions=None, **config):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    cfg = {"instrument_id": INSTRUMENT, "stop_loss_pct": 10.0, "allow_long": True,
           "allow_short": True, "use_martingale": False, "martingale_max_doublings": 2, **config}
    stub = SimpleNamespace(
        id="S-1", signal_bar_type=BAR, instrument=object(), config=SimpleNamespace(**cfg),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _exit_pending=False, _deferred_entry=None, _size_mult=1.0,
        _advance=lambda bar, trade: signals,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter=lambda side, price: calls.append(("enter", side, price)),
    )
    for name in ("_stop_hit", "_latch_exit", "_is_flat", "_avg_px"):
        setattr(stub, name, MethodType(getattr(DualFastRsiBodyFilterFlip, name), stub))
    return stub, calls, state


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_flat_signal_enters_through_sizing_path():
    stub, calls, _ = _bar_stub(signals=(False, True, False))
    DualFastRsiBodyFilterFlip.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", OrderSide.SELL, 100.0)]
    stub2, calls2, _ = _bar_stub(signals=(False, True, False), allow_short=False)
    DualFastRsiBodyFilterFlip.on_bar(stub2, _market_bar(101.0, 99.0, 100.0))
    assert calls2 == []


def test_flip_closes_first_and_opens_only_after_position_closed():
    stub, calls, state = _bar_stub(short=True, signals=(True, False, False))
    DualFastRsiBodyFilterFlip.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry == (OrderSide.BUY, 101.0)
    state["positions"] = []
    DualFastRsiBodyFilterFlip.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert calls[-1] == ("enter", OrderSide.BUY, 101.0)


def test_flip_not_opened_while_opposite_side_open_or_pending():
    stub, calls, _ = _bar_stub(long=True, signals=(False, True, False))
    DualFastRsiBodyFilterFlip.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    DualFastRsiBodyFilterFlip.on_position_closed(stub, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls if c[0] == "enter"]
    stub2, calls2, state2 = _bar_stub(long=True, signals=(False, True, False))
    DualFastRsiBodyFilterFlip.on_bar(stub2, _market_bar(102.0, 98.0, 101.0))
    state2["positions"] = []
    stub2._has_pending = lambda: True
    DualFastRsiBodyFilterFlip.on_position_closed(stub2, SimpleNamespace(instrument_id=INSTRUMENT))
    assert not [c for c in calls2 if c[0] == "enter"]


def test_same_bar_exit_signal_flattens_flip_without_entry():
    stub, calls, _ = _bar_stub(long=True, signals=(False, True, True))
    DualFastRsiBodyFilterFlip.on_bar(stub, _market_bar(102.0, 98.0, 101.0))
    assert calls == [("close", INSTRUMENT, True)]
    assert stub._deferred_entry is None


def test_martingale_multiplier_doubles_on_loss_and_is_capped():
    stub, calls, _ = _bar_stub(long=True, signals=(False, False, True), avg_px_open=100.0,
                               use_martingale=True)
    for expected in (2.0, 4.0, 4.0):
        DualFastRsiBodyFilterFlip.on_bar(stub, _market_bar(100.0, 98.0, 99.0))
        assert stub._size_mult == expected
    DualFastRsiBodyFilterFlip.on_bar(stub, _market_bar(102.0, 99.0, 101.0))
    assert stub._size_mult == 1.0
    assert all(c == ("close", INSTRUMENT, True) for c in calls)


def test_long_stop_boundary_closes_reduce_only_and_latches():
    stub, calls, _ = _bar_stub(long=True, avg_px_open=100.0)
    DualFastRsiBodyFilterFlip.on_bar(stub, _market_bar(101.0, 90.01, 95.0))
    assert calls == []
    DualFastRsiBodyFilterFlip.on_bar(stub, _market_bar(101.0, 90.0, 95.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_short_stop_uses_actual_average_entry_without_flip():
    stub, calls, _ = _bar_stub(short=True, avg_px_open=100.0, signals=(True, False, False))
    DualFastRsiBodyFilterFlip.on_bar(stub, _market_bar(109.99, 99.0, 105.0))
    assert calls == [("close", INSTRUMENT, True)]  # plain flip close, no stop
    stub2, calls2, _ = _bar_stub(short=True, avg_px_open=100.0, signals=(True, False, False))
    DualFastRsiBodyFilterFlip.on_bar(stub2, _market_bar(110.0, 99.0, 105.0))
    assert calls2 == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub2._deferred_entry is None


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    DualFastRsiBodyFilterFlip.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert ("close", INSTRUMENT, True) in calls


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _bar_stub(pending=True, signals=(True, False, False))
    stub._exit_pending = True
    DualFastRsiBodyFilterFlip.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    DualFastRsiBodyFilterFlip.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert stub._exit_pending is False and calls[-1] == ("enter", OrderSide.BUY, 100.0)


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return DualFastRsiBodyFilterFlipConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.5},
    {"max_total_exposure_fraction": 1.2},
    {"use_martingale": True},
    {"use_martingale": True, "order_fraction": 0.1},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"allow_long": False, "allow_short": False},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        DualFastRsiBodyFilterFlip(_config(**overrides))


def test_martingale_at_static_invariant_boundary_is_accepted():
    DualFastRsiBodyFilterFlip(_config(use_martingale=True, order_fraction=0.09))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = DualFastRsiBodyFilterFlip(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is True
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(0.3)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


if __name__ == "__main__":
    unittest.main()

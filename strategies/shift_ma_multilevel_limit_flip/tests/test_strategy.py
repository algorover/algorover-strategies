import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.shift_ma_multilevel_limit_flip import ShiftMaMultilevelLimitFlip, ShiftMaMultilevelLimitFlipConfig
from strategies.shift_ma_multilevel_limit_flip.strategy import shifted_line


def _bar(bar_type: BarType, open_px: float, high: float, low: float, close: float, ts: int) -> Bar:
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{open_px:.2f}"),
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=Price.from_str(f"{close:.2f}"),
        volume=Quantity.from_str("1000.0000"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL")
        self.config = ShiftMaMultilevelLimitFlipConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=self.bar_type,
            sma_period=3,
            warmup_days=5,
        )
        self.strategy = ShiftMaMultilevelLimitFlip(self.config)

    def test_shifted_line(self) -> None:
        self.assertAlmostEqual(shifted_line(100.0, -5.0, 0.01), 95.0)

    def test_advance_numeric_path(self) -> None:
        for idx in range(10):
            close = 100.0 + idx
            ohlc4 = close
            result = self.strategy._advance(
                _bar(self.bar_type, ohlc4, ohlc4 + 1, ohlc4 - 1, ohlc4, (idx + 1) * 86_400_000_000_000),
                trade=False,
            )
        self.assertIsNone(result)



# --- Strategy Refactor V3 contract -------------------------------------------------

import ast  # noqa: E402
import json as _json  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
from types import MethodType, SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
from nautilus_trader.model.data import BarType as _BarType  # noqa: E402
from nautilus_trader.model.enums import OrderSide  # noqa: E402
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId  # noqa: E402

from strategies.shift_ma_multilevel_limit_flip import strategy as strategy_module  # noqa: E402

PACKAGE = _Path(__file__).resolve().parents[1]
INSTRUMENT = "ETHUSDT-PERP.BINANCE"
Cls = strategy_module.ShiftMaMultilevelLimitFlip
CfgCls = strategy_module.ShiftMaMultilevelLimitFlipConfig


def _preset() -> dict:
    return _json.loads((PACKAGE / "configs/default.json").read_text())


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
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    base = _preset()["strategy"]
    one = _size(_sizing_stub(initial_capital=10000.0, leverage=1.0, max_equivalent_leverage=4.0))
    event = _event(capsys)
    two = _size(_sizing_stub(initial_capital=10000.0, leverage=2.0, max_equivalent_leverage=4.0))
    _event(capsys)
    expected = 10000.0 * base["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2.0 * expected, abs=0.01)
    assert float(two) > float(one)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "shift-ma-multilevel-limit-flip"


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
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return CfgCls(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = Cls(_config())
    manifest = _json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue["default_leverage"] == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.max_equivalent_leverage >= strategy.config.leverage
    assert 0 < strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    assert {"position_control", "risk_exit"} <= {c["kind"] for c in manifest["risk_controls"]}


def test_stop_loss_hit_uses_scaled_boundaries():
    hit = strategy_module.stop_loss_hit
    assert hit(1, 100.0, 101.0, 90.0, 10.0)
    assert not hit(1, 100.0, 101.0, 90.01, 10.0)
    assert hit(-1, 100.0, 110.0, 99.0, 10.0)
    assert hit(-1, 100.0, 120.0, 99.0, 20.0)
    assert not hit(-1, 100.0, 109.99, 99.0, 10.0)
    assert hit(1, None, 101.0, 99.0, 10.0)


def _flow_stub(*, side=0, pending=False, avg=100.0, positions=None):
    calls = []
    st = {"side": side, "pending": pending,
          "positions": ([SimpleNamespace(avg_px_open=avg)] if side else []) if positions is None else positions}
    stub = SimpleNamespace(
        id="S-1", config=SimpleNamespace(instrument_id=INSTRUMENT, stop_loss_pct=20.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: st["side"] > 0,
                                  is_net_short=lambda i: st["side"] < 0),
        cache=SimpleNamespace(positions_open=lambda **kw: st["positions"]),
        _exit_pending=False, _deferred_entry=None, _fills_at_level=2,
        _has_pending=lambda: st["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _open=lambda target, price: calls.append(("enter", target, price)),
    )
    for name in ("_current_side", "_latch_exit", "_stop_required"):
        setattr(stub, name, MethodType(getattr(Cls, name), stub))
    return stub, calls, st


def _hl_bar(high, low):
    return SimpleNamespace(high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low))


def test_stop_latch_closes_reduce_only_and_holds_until_flat():
    stub, calls, st = _flow_stub(side=1, avg=100.0)
    edge = 100.0 * (100.0 - 20.0) / 100.0
    assert not stub._stop_required(1, _hl_bar(101.0, edge + 0.01))
    assert stub._stop_required(1, _hl_bar(101.0, edge))
    assert stub._latch_exit(True) is True
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    st.update(side=0, positions=[], pending=True)
    assert stub._latch_exit(False) is True and stub._exit_pending is True
    st["pending"] = False
    stub._deferred_entry = (1, 50.0)
    assert stub._fills_at_level == 0
    assert stub._latch_exit(False) is False and stub._exit_pending is False
    assert not [c for c in calls if c[0] == "enter"]


def test_restart_position_without_average_entry_is_closed():
    stub, _, _ = _flow_stub(side=-1, positions=[])
    assert stub._stop_required(-1, _hl_bar(101.0, 99.0))


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.34},
    {"max_total_exposure_fraction": 1.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Cls(_config(**overrides))


def test_third_level_leg_approved_and_fourth_rejected(capsys):
    stub = _sizing_stub()
    # Use an explicit leverage cap for this ladder-boundary scenario.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    cfg = stub.config
    leg = cfg.initial_capital * cfg.leverage * cfg.order_fraction
    assert _size(stub, gross=2 * leg) is not None
    _event(capsys)
    assert _size(stub, gross=3 * leg) is None
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def _entry_stub(*, long=False, short=False, lots=0, approve=True):
    submitted = []
    stub = SimpleNamespace(
        signal_bar_type="B", instrument=SimpleNamespace(price_increment=0.01),
        config=SimpleNamespace(instrument_id=INSTRUMENT, long_lines=3, short_lines=3,
                               long_level1_pct=-5.0, long_level2_pct=-10.0, long_level3_pct=-15.0,
                               short_level1_pct=5.0, short_level2_pct=10.0, short_level3_pct=15.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        _fills_at_level=lots, _exit_pending=False,
        _advance=lambda bar, trade: 100.0, _current_side=lambda: 1 if long else (-1 if short else 0),
        _stop_required=lambda side, bar: False, _has_pending=lambda: False,
        _enter=lambda side, price: submitted.append((side, price)) or approve,
        close_all_positions=lambda i, reduce_only: submitted.append(("close", reduce_only)),
    )
    return stub, submitted


def _range_bar(low, high):
    return SimpleNamespace(bar_type="B", low=SimpleNamespace(as_double=lambda: low),
                           high=SimpleNamespace(as_double=lambda: high))


def test_bar_that_submits_long_leg_skips_opposite_short_leg():
    stub, submitted = _entry_stub()
    Cls.on_bar(stub, _range_bar(94.0, 106.0))
    assert submitted == [(OrderSide.BUY, 95.0)] and stub._fills_at_level == 1


def test_no_long_leg_after_third_level():
    stub, submitted = _entry_stub(lots=3)
    Cls.on_bar(stub, _range_bar(84.0, 99.0))
    assert submitted == []


def test_long_position_touching_a_level_exits_at_baseline_first():
    stub, submitted = _entry_stub(long=True, lots=1)
    Cls.on_bar(stub, _range_bar(89.0, 99.0))
    assert submitted == [("close", True)] and stub._fills_at_level == 0

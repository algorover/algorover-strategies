import math
import unittest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.macd_weekly_gate_daily_cross_low_exit_long import (
    MacdWeeklyGateDailyCrossLowExitLong,
    MacdWeeklyGateDailyCrossLowExitLongConfig,
)


def _bar(close: float, ts: int, spec: str = "1-DAY") -> Bar:
    bar_type = BarType.from_str(f"BTCUSDT-PERP.BINANCE-{spec}-LAST-EXTERNAL")
    return Bar(
        bar_type=bar_type,
        open=Price.from_str(f"{close - 200:.1f}"),
        high=Price.from_str(f"{close + 400:.1f}"),
        low=Price.from_str(f"{close - 400:.1f}"),
        close=Price.from_str(f"{close:.1f}"),
        volume=Quantity.from_str("210.0"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = MacdWeeklyGateDailyCrossLowExitLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
        )
        self.assertEqual(config.macd_fast_length, 12)

    def test_indicator_path_warms(self) -> None:
        config = MacdWeeklyGateDailyCrossLowExitLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL"),
            macd_fast_length=3,
            macd_slow_length=6,
            macd_signal_length=3,
        )
        strategy = MacdWeeklyGateDailyCrossLowExitLong(config)
        for i in range(20):
            close = 50000.0 + math.sin(i / 2.5) * 1200.0
            strategy._update_weekly(_bar(close, i + 1, spec="1-WEEK"), trade=False)
            strategy._update_daily(_bar(close, i + 1), trade=False)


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

from strategies.macd_weekly_gate_daily_cross_low_exit_long import strategy as strategy_module  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]
CLS = strategy_module.MacdWeeklyGateDailyCrossLowExitLong
SLUG = "macd-weekly-gate-daily-cross-low-exit-long"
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
    return strategy_module.MacdWeeklyGateDailyCrossLowExitLongConfig(**cfg)


@pytest.mark.parametrize("overrides", [
    {'order_fraction': 0.5},
    {'max_total_exposure_fraction': 1.5},
    {'leverage': 0.5},
    {'stop_loss_pct': 0.05},
    {'stop_loss_pct': 100.0},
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




def _daily_stub(*, long=False, short=False, pending=False, avg_px_open=100.0, open_positions=None,
                cross=None, weekly_bullish=True):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if (long or short) else []
    state = {"positions": positions if open_positions is None else open_positions}
    prev = {"golden": (-1.0, 0.0), "death": (1.0, 0.0), None: (1.0, 0.0)}[cross]
    now = {"golden": (1.0, 0.0), "death": (-1.0, 0.0), None: (1.0, 0.0)}[cross]
    stub = SimpleNamespace(
        id="S-1", config=SimpleNamespace(instrument_id=V3_INSTRUMENT, stop_loss_pct=10.0),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: short),
        cache=SimpleNamespace(positions_open=lambda **kw: state["positions"]),
        _daily_macd=SimpleNamespace(initialized=True, line=now[0], signal_value=now[1],
                                    update_raw=lambda c: None),
        _prev_daily_line=prev[0], _prev_daily_signal=prev[1],
        _weekly_bullish=weekly_bullish, _vol_stop_price=0.0, _exit_pending=False,
        _has_pending=lambda: pending,
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _enter_long=lambda price: calls.append(("enter", price)),
    )
    for name in ("_stop_hit", "_latch_exit"):
        setattr(stub, name, MethodType(getattr(CLS, name), stub))
    return stub, calls, state


def _daily_bar(low, close):
    value = lambda v: SimpleNamespace(as_double=lambda: v)
    return SimpleNamespace(low=value(low), close=value(close))


def test_golden_cross_under_weekly_gate_enters_long():
    stub, calls, _ = _daily_stub(cross="golden")
    CLS._update_daily(stub, _daily_bar(99.0, 100.0), trade=True)
    assert calls == [("enter", 100.0)]
    stub2, calls2, _ = _daily_stub(cross="golden", weekly_bullish=False)
    CLS._update_daily(stub2, _daily_bar(99.0, 100.0), trade=True)
    assert calls2 == []


def test_avg_px_open_stop_boundary_closes_reduce_only_and_latches():
    stub, calls, _ = _daily_stub(long=True, avg_px_open=100.0)
    CLS._update_daily(stub, _daily_bar(90.01, 95.0), trade=True)
    assert calls == []
    CLS._update_daily(stub, _daily_bar(90.0, 95.0), trade=True)
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_death_cross_low_stop_kept():
    # As in the source, the stop is set to the death-cross bar low, so that bar's low meets it.
    stub, calls, _ = _daily_stub(long=True, cross="death")
    CLS._update_daily(stub, _daily_bar(98.0, 99.0), trade=True)
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._vol_stop_price == 0.0 and stub._exit_pending is True


def test_restart_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _daily_stub(long=True, open_positions=[])
    CLS._update_daily(stub, _daily_bar(99.0, 100.0), trade=True)
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]
    assert stub._exit_pending is True


def test_restart_position_stop_rebuilt_from_avg_px_open():
    stub, calls, _ = _daily_stub(long=True, avg_px_open=200.0)
    CLS._update_daily(stub, _daily_bar(180.01, 190.0), trade=True)
    assert calls == []
    CLS._update_daily(stub, _daily_bar(180.0, 190.0), trade=True)
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_unexpected_short_is_closed_not_held():
    stub, calls, _ = _daily_stub(short=True, cross="golden")
    CLS._update_daily(stub, _daily_bar(99.0, 100.0), trade=True)
    assert calls == [("cancel", V3_INSTRUMENT), ("close", V3_INSTRUMENT, True)]


def test_exit_latch_holds_until_flat_without_pending():
    stub, calls, _ = _daily_stub(pending=True, cross="golden")
    stub._exit_pending = True
    CLS._update_daily(stub, _daily_bar(99.0, 100.0), trade=True)
    assert stub._exit_pending is True and not [c for c in calls if c[0] == "enter"]
    stub._has_pending = lambda: False
    stub._prev_daily_line, stub._prev_daily_signal = -1.0, 0.0
    CLS._update_daily(stub, _daily_bar(99.0, 100.0), trade=True)
    assert stub._exit_pending is False and calls[-1] == ("enter", 100.0)


def test_held_long_does_not_add():
    stub, calls, _ = _daily_stub(long=True, cross="golden")
    CLS._update_daily(stub, _daily_bar(99.0, 100.0), trade=True)
    assert calls == []


if __name__ == "__main__":
    unittest.main()

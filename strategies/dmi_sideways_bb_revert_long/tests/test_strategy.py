import ast
import json
import unittest
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.objects import Price, Quantity

from strategies.dmi_sideways_bb_revert_long import (
    DmiSidewaysBbRevertLong,
    DmiSidewaysBbRevertLongConfig,
)
from strategies.dmi_sideways_bb_revert_long import strategy as module
from strategies.dmi_sideways_bb_revert_long.strategy import _stop_hit

PACKAGE = Path(__file__).resolve().parents[1]
INSTRUMENT = InstrumentId.from_str("ETHUSDT-PERP.BINANCE")
BAR_TYPE = BarType.from_str("ETHUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL")


def _bar(bar_type: BarType, close: float, high: float, low: float, index: int) -> Bar:
    ts = index * 14_400_000_000_000
    px = Price.from_str(f"{close:.2f}")
    return Bar(
        bar_type=bar_type,
        open=px,
        high=Price.from_str(f"{high:.2f}"),
        low=Price.from_str(f"{low:.2f}"),
        close=px,
        volume=Quantity.from_str("1.0"),
        ts_event=ts,
        ts_init=ts,
    )


class PackageTests(unittest.TestCase):
    def test_config_constructs(self) -> None:
        config = DmiSidewaysBbRevertLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL"),
        )
        strategy = DmiSidewaysBbRevertLong(config)
        self.assertEqual(strategy.config.dmi_spread_max, 20.0)

    def test_advance_synthetic_bars(self) -> None:
        bar_type = BarType.from_str("BTCUSDT-PERP.BINANCE-4-HOUR-LAST-EXTERNAL")
        config = DmiSidewaysBbRevertLongConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=bar_type,
            bb_length=5,
            dmi_length=5,
        )
        strategy = DmiSidewaysBbRevertLong(config)
        price = 50000.0
        for index in range(30):
            price += 60.0 if index % 2 == 0 else -40.0
            strategy._advance(
                _bar(bar_type, price, price + 80.0, price - 80.0, index),
                trade=False,
            )


def _preset() -> dict:
    return json.loads((PACKAGE / "configs/default.json").read_text())["strategy"]


def _sizing_strategy(**overrides):
    cfg = {**_preset(), **overrides}
    return SimpleNamespace(
        config=SimpleNamespace(**cfg), portfolio=object(), cache=object(),
        instrument=SimpleNamespace(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                                   make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(strategy, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = SimpleNamespace(
        current_equity=equity or strategy.config.initial_capital,
        current_gross_exposure=gross, reserved_open_order_exposure=reserved,
    )
    with patch.object(module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = DmiSidewaysBbRevertLong._qty(strategy, 100.0)
    reader.assert_called_once_with(strategy.portfolio, strategy.cache,
                                   [strategy.config.instrument_id], fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return json.loads(lines[0].removeprefix("EDGE_EVENT "))


@pytest.mark.parametrize("leverage", [1.0, 2.0])
def test_approval_linear_in_leverage_with_contract_multiplier(leverage, capsys):
    strategy = _sizing_strategy(leverage=leverage)
    quantity = _size(strategy)
    assert quantity == pytest.approx(100000.0 * leverage * 0.3 / (100.0 * 2.0))
    event = _event(capsys)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "dmi-sideways-bb-revert-long"
    assert event["context"]["target_notional"] == pytest.approx(30000.0 * leverage)


@pytest.mark.parametrize("kind", ["position", "reservation"])
def test_rejects_excess_exposure(kind, capsys):
    strategy = _sizing_strategy()
    c = strategy.config
    cap = c.initial_capital * c.max_equivalent_leverage
    kwargs = {"position": {"gross": cap}, "reservation": {"reserved": cap}}[kind]
    assert _size(strategy, **kwargs) is None
    event = _event(capsys)
    assert event["event"] == "order_sizing.rejected"
    assert event["error"]["code"] == "order_sizing_exposure_limit_exceeded"
    assert event["error"]["effect"] == "known_no_effect"
    assert event["error"]["retry_safe"] is False
    assert event["error"]["recovery"] == "correct_input"


def test_every_sizing_call_passes_explicit_snapshot():
    tree = ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    reads = [n for n in ast.walk(tree) if isinstance(n, ast.Attribute)
             and n.attr in {"balance_total", "account_for_venue", "notional_fraction"}]
    assert reads == []


def test_stop_hit_uses_actual_average_fill_and_fails_closed():
    assert not _stop_hit(100.0, 90.01, 10.0)
    assert _stop_hit(100.0, 90.0, 10.0)
    assert _stop_hit(None, 150.0, 10.0)


def _bar_strategy(*, flat_after: int, pending: bool = False, avg: float = 100.0):
    calls = []
    state = {"bars": 0}
    strategy = SimpleNamespace(
        config=SimpleNamespace(instrument_id="TEST", stop_loss_pct=10.0),
        signal_bar_type="BAR", instrument=object(), id="S", _exit_pending=False,
        _advance=lambda bar, trade: (True, True, False),
        portfolio=SimpleNamespace(is_net_long=lambda ident: state["bars"] < flat_after,
                                  is_flat=lambda ident: state["bars"] >= flat_after),
        cache=SimpleNamespace(positions_open=lambda **kw: (
            [SimpleNamespace(avg_px_open=avg)] if state["bars"] < flat_after else [])),
        _has_pending=lambda: pending,
        cancel_all_orders=lambda ident: calls.append("cancel"),
        close_all_positions=lambda ident, reduce_only: calls.append(("close", reduce_only)),
        _enter=Mock(),
    )
    strategy._stop_required = MethodType(DmiSidewaysBbRevertLong._stop_required, strategy)
    return strategy, calls, state


def _signal_bar(low: float):
    return SimpleNamespace(bar_type="BAR", low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: 95.0))


def test_stop_latches_reduce_only_close_until_flat_without_pending():
    strategy, calls, state = _bar_strategy(flat_after=2)
    DmiSidewaysBbRevertLong.on_bar(strategy, _signal_bar(89.0))
    assert calls == ["cancel", ("close", True)] and strategy._exit_pending
    state["bars"] = 1  # still long, price recovered: latch keeps closing
    DmiSidewaysBbRevertLong.on_bar(strategy, _signal_bar(99.0))
    assert calls[-2:] == ["cancel", ("close", True)] and strategy._exit_pending
    state["bars"] = 2  # flat and no pending orders: latch clears, no new entry this bar
    DmiSidewaysBbRevertLong.on_bar(strategy, _signal_bar(99.0))
    assert not strategy._exit_pending
    strategy._enter.assert_not_called()


def test_stop_latch_waits_for_pending_orders_when_flat():
    strategy, calls, state = _bar_strategy(flat_after=0, pending=True)
    strategy._exit_pending = True
    DmiSidewaysBbRevertLong.on_bar(strategy, _signal_bar(99.0))
    assert calls == ["cancel"] and strategy._exit_pending
    strategy._enter.assert_not_called()


def test_no_stop_above_threshold_allows_signal_logic():
    strategy, calls, _ = _bar_strategy(flat_after=1)
    DmiSidewaysBbRevertLong.on_bar(strategy, _signal_bar(95.0))
    assert calls == [] and not strategy._exit_pending
    strategy._enter.assert_not_called()  # already long: no add-on entry


def test_invalid_config_rejected():
    with pytest.raises(ValueError, match="exposure envelope"):
        DmiSidewaysBbRevertLong(DmiSidewaysBbRevertLongConfig(
            instrument_id=INSTRUMENT, bar_type=BAR_TYPE,
            order_fraction=0.5, max_total_exposure_fraction=0.4))
    with pytest.raises(ValueError, match="stop_loss_pct"):
        DmiSidewaysBbRevertLong(DmiSidewaysBbRevertLongConfig(
            instrument_id=INSTRUMENT, bar_type=BAR_TYPE, stop_loss_pct=0.0001))


def test_preset_loads_into_config_class():
    config = DmiSidewaysBbRevertLongConfig.parse(json.dumps(_preset()))
    strategy = DmiSidewaysBbRevertLong(config)
    assert strategy.config.instrument_id == INSTRUMENT
    assert (config.initial_capital, config.leverage, config.order_fraction) == (100000.0, 1.0, 0.3)
    assert config.leverage * config.order_fraction == pytest.approx(0.3)  # old notional_fraction


def test_manifest_declarations_match_preset():
    manifest = json.loads((PACKAGE / "marketplace.json").read_text())
    preset = _preset()
    definitions = {item["name"]: item for item in manifest["parameter_definitions"]}
    assert definitions.keys() == preset.keys()
    assert definitions["max_equivalent_leverage"]["role"] == "public_runtime"
    assert definitions["max_total_exposure_fraction"]["role"] == "strategy_private"
    assert definitions["max_total_exposure_fraction"]["editable"] is False
    profile = manifest["execution_profile"]
    assert profile["default_leverage"] == profile["required_leverage"] == preset["leverage"]
    assert profile["maximum_supported_leverage"] >= preset["leverage"]
    venue = json.loads((PACKAGE / "configs/default.json").read_text())["backtest"]["venues"]["BINANCE"]
    assert venue["starting_balance"] == preset["initial_capital"]
    assert venue["default_leverage"] == preset["leverage"]
    assert preset["order_fraction"] <= preset["max_total_exposure_fraction"] <= 1.0


if __name__ == "__main__":
    unittest.main()

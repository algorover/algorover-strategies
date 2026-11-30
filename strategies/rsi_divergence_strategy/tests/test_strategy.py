import json
import unittest
from pathlib import Path

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.rsi_divergence_strategy import (
    RsiDivergenceStrategy,
    RsiDivergenceStrategyConfig,
)
from strategies.rsi_divergence_strategy.strategy import _is_pivot


class RsiDivergenceStrategyTests(unittest.TestCase):
    def test_fmz_defaults_construct_explicitly(self):
        config = RsiDivergenceStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL",
            ),
            rsi_length=14,
            pivot_right=3,
            pivot_left=1,
            take_profit_rsi_level=80.0,
            range_upper=60,
            range_lower=5,
            stop_loss_type="NONE",
            stop_loss_pct=5.0,
            atr_length=14,
            atr_multiplier=3.5,
            ema_rsi_length=20,
            fast_ema_length=14,
        )
        strategy = RsiDivergenceStrategy(config)
        self.assertEqual(strategy.config.pivot_right, 3)
        self.assertEqual(strategy.config.stop_loss_type, "NONE")

    def test_pivot_helper_uses_right_offset_candidate(self):
        values = [50.0, 30.0, 40.0, 45.0, 47.0]
        self.assertTrue(_is_pivot(values, left=1, right=3, find_low=True))
        self.assertFalse(_is_pivot(values, left=1, right=3, find_low=False))

    def test_divergence_direction_matches_source(self):
        config = RsiDivergenceStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL",
            ),
        )
        strategy = RsiDivergenceStrategy(config)
        strategy._previous_low_pivot = (0, 25.0, 100.0)
        strategy._rsi_bar_index = 9
        strategy._rsi_window.extend([40.0, 30.0, 35.0, 38.0, 42.0])
        strategy._low_window.extend([101.0, 95.0, 98.0, 99.0, 100.0])
        strategy._high_window.extend([102.0, 97.0, 100.0, 101.0, 102.0])
        regular_bull, hidden_bull, _, _ = strategy._detect_divergences()
        self.assertTrue(regular_bull)
        self.assertFalse(hidden_bull)

    def test_recommended_preset_is_loadable_and_consistent(self):
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy_data = payload["strategy"]
        config = RsiDivergenceStrategyConfig(
            **{
                **strategy_data,
                "instrument_id": InstrumentId.from_str(strategy_data["instrument_id"]),
                "bar_type": BarType.from_str(strategy_data["bar_type"]),
            },
        )
        RsiDivergenceStrategy(config)
        market = payload["backtest"]["markets"][0]
        self.assertEqual(str(config.instrument_id), market["instrument_id"])
        self.assertEqual(str(config.bar_type), market["bar_type"])
        self.assertFalse(payload["backtest"]["download"])

    def test_percentage_trailing_stop_requires_downward_cross(self):
        config = RsiDivergenceStrategyConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str(
                "BTCUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL",
            ),
            stop_loss_type="PERC",
        )
        strategy = RsiDivergenceStrategy(config)
        strategy._low_window.append(96.0)
        strategy._trailing_stop = 95.0
        strategy._close_before_current = 100.0
        self.assertTrue(strategy._trailing_stop_crossed(94.0))


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
from nautilus_trader.model.data import BarType as _BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId as _InstrumentId

from strategies.rsi_divergence_strategy import strategy as strategy_module
from strategies.rsi_divergence_strategy.strategy import RsiDivergenceStrategy, RsiDivergenceStrategyConfig

PACKAGE = _Path(__file__).resolve().parents[1]
SLUG = "rsi-divergence-strategy"


def _preset() -> dict:
    return _json.loads((PACKAGE / "configs/default.json").read_text())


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
        result = RsiDivergenceStrategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=50.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=50.0))
    _event(capsys)
    expected = cfg["initial_capital"] * 1.0 * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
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
    tree = _ast.parse((PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert len(calls) == 1
    assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
            "max_equivalent_leverage"} <= {k.arg for k in calls[0].keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


def _config(**overrides):
    cfg = {**_preset()["strategy"], **overrides}
    cfg["instrument_id"] = _InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = _BarType.from_str(cfg["bar_type"])
    return RsiDivergenceStrategyConfig(**cfg)


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _preset()
    strategy = RsiDivergenceStrategy(_config())
    venue = preset["backtest"]["venues"]["BINANCE"]
    manifest = _json.loads((PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    assert strategy.config.initial_capital == venue["starting_balance"]
    assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1.0
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    kinds = {control["kind"] for control in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds


INSTRUMENT = "HYPEUSDT-PERP.BINANCE"
BAR = _BarType.from_str("HYPEUSDT-PERP.BINANCE-30-MINUTE-LAST-EXTERNAL")
Strategy_ = RsiDivergenceStrategy


def test_last_allowed_leg_succeeds_and_next_leg_is_rejected(capsys):
    stub = _sizing_stub()
    # Exercise this ladder boundary with an explicit current-core leverage cap.
    stub.config.max_equivalent_leverage = stub.config.leverage * stub.config.max_total_exposure_fraction
    cfg = stub.config
    leg = cfg.initial_capital * cfg.leverage * cfg.order_fraction
    assert strategy_module.MAX_ENTRIES == 2
    assert _size(stub, gross=leg) is not None  # second (last allowed) leg
    assert _event(capsys)["event"] == "order_sizing.approved"
    assert _size(stub, gross=2 * leg) is None  # a third leg would exceed the envelope
    assert _event(capsys)["error"]["code"] == "order_sizing_exposure_limit_exceeded"


def _bar_stub(*, long=False, pending=False, signals=(False, False, False, False),
              avg_px_open=100.0, open_positions=None, entry_count=0):
    calls = []
    positions = [SimpleNamespace(avg_px_open=avg_px_open)] if long else []
    live = {"positions": positions if open_positions is None else open_positions,
            "pending": pending}
    cfg = _preset()["strategy"]
    stub = SimpleNamespace(
        id="S-1", instrument=object(),
        config=SimpleNamespace(**{**cfg, "instrument_id": INSTRUMENT, "bar_type": BAR}),
        portfolio=SimpleNamespace(is_net_long=lambda i: long, is_net_short=lambda i: False),
        cache=SimpleNamespace(positions_open=lambda **kw: live["positions"]),
        _exit_pending=False, _entry_count=entry_count, _trailing_stop=None,
        _previous_rsi=0.5, _rsi=SimpleNamespace(value=0.6),
        _advance=lambda bar: signals,
        _has_pending=lambda: live["pending"],
        cancel_all_orders=lambda i: calls.append(("cancel", i)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", i, reduce_only)),
        _submit_entry=lambda price: calls.append(("enter", price)) or True,
    )
    for name in ("_latch_exit", "_hard_stop_hit"):
        setattr(stub, name, MethodType(getattr(Strategy_, name), stub))
    return stub, calls, live


def _market_bar(high, low, close):
    return SimpleNamespace(bar_type=BAR, high=SimpleNamespace(as_double=lambda: high),
                           low=SimpleNamespace(as_double=lambda: low),
                           close=SimpleNamespace(as_double=lambda: close))


def test_entries_stop_at_source_leg_bound():
    stub, calls, _ = _bar_stub(long=True, signals=(True, False, False, False), entry_count=1)
    Strategy_.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", 100.0)] and stub._entry_count == 2
    Strategy_.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("enter", 100.0)]


def test_bearish_divergence_exit_is_reduce_only():
    stub, calls, _ = _bar_stub(long=True, signals=(False, False, True, False), entry_count=1)
    Strategy_.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._entry_count == 0


def test_hard_stop_uses_actual_average_entry_and_latches():
    stub, calls, live = _bar_stub(long=True, avg_px_open=100.0,
                                  signals=(True, False, False, False), entry_count=1)
    Strategy_.on_bar(stub, _market_bar(101.0, 92.01, 95.0))
    assert calls == [("enter", 95.0)]
    Strategy_.on_bar(stub, _market_bar(101.0, 92.0, 95.0))
    assert calls[-2:] == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]
    assert stub._exit_pending is True
    live["positions"], live["pending"] = [], True
    stub.portfolio = SimpleNamespace(is_net_long=lambda i: False, is_net_short=lambda i: False)
    Strategy_.on_bar(stub, _market_bar(101.0, 92.0, 95.0))
    assert stub._exit_pending is True and calls[-1][0] == "cancel"
    live["pending"] = False
    Strategy_.on_bar(stub, _market_bar(101.0, 92.0, 95.0))
    assert stub._exit_pending is False and stub._entry_count == 1
    assert calls[-1] == ("enter", 95.0)


def test_restart_position_stop_is_rebuilt_from_average_entry():
    # No per-entry state is stored: after a restart the stop derives from avg_px_open.
    stub, calls, _ = _bar_stub(long=True, avg_px_open=50.0, entry_count=0)
    Strategy_.on_bar(stub, _market_bar(51.0, 46.01, 47.0))
    assert calls == []
    Strategy_.on_bar(stub, _market_bar(51.0, 46.0, 47.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_net_position_without_strategy_record_is_closed():
    stub, calls, _ = _bar_stub(long=True, open_positions=[])
    Strategy_.on_bar(stub, _market_bar(101.0, 99.0, 100.0))
    assert calls == [("cancel", INSTRUMENT), ("close", INSTRUMENT, True)]


def test_default_take_profit_level_is_on_source_scale():
    # Nautilus RSI is 0-1; the source 0-100 level is kept unchanged (owner decision).
    assert _preset()["strategy"]["take_profit_rsi_level"] == 80.0


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.02},
    {"hard_stop_loss_pct": 0.05},
    {"hard_stop_loss_pct": 100.0},
    {"stop_loss_pct": 0.0},
    {"stop_loss_type": "OTHER"},
    {"max_total_exposure_fraction": 1.5},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        Strategy_(_config(**overrides))


if __name__ == "__main__":
    unittest.main()

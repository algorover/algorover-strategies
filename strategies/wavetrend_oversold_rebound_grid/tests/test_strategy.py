from __future__ import annotations

import json
from pathlib import Path
import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.wavetrend_oversold_rebound_grid.strategy import PineEma
from strategies.wavetrend_oversold_rebound_grid.strategy import WaveTrendOversoldReboundGridConfig
from strategies.wavetrend_oversold_rebound_grid.strategy import WaveTrendSignal
from strategies.wavetrend_oversold_rebound_grid.strategy import wavetrend_action


class PineEmaTest(unittest.TestCase):
    def test_uses_first_value_seed_and_recursive_alpha(self) -> None:
        ema = PineEma(3)
        self.assertEqual(ema.update(10.0), 10.0)
        self.assertEqual(ema.update(14.0), 12.0)
        self.assertEqual(ema.update(12.0), 12.0)


class WaveTrendSignalTest(unittest.TestCase):
    def test_requires_four_finite_wt1_values(self) -> None:
        signal = WaveTrendSignal(channel_length=2, average_length=2)
        outputs = [signal.update(value) for value in [10.0, 11.0, 12.0, 13.0, 14.0]]
        self.assertIsNone(outputs[0])
        self.assertIsNone(outputs[1])
        self.assertIsNone(outputs[2])
        self.assertIsNone(outputs[3])
        self.assertIsNotNone(outputs[4])

    def test_source_default_config_is_explicitly_constructible(self) -> None:
        config = WaveTrendOversoldReboundGridConfig(
            instrument_id=InstrumentId.from_str("BTCUSDT-PERP.BINANCE"),
            bar_type=BarType.from_str("BTCUSDT-PERP.BINANCE-15-MINUTE-LAST-EXTERNAL"),
            channel_length=40,
            average_length=60,
            overbought_level_1=40,
            overbought_level_2=50,
            overbought_level_3=70,
            overbought_level_4=80,
            overbought_level_5=100,
            oversold_level_1=-40,
            oversold_level_2=-45,
            oversold_level_3=-50,
            oversold_level_4=-55,
            oversold_level_5=-65,
            oversold_level_6=-75,
            oversold_level_7=-85,
            oversold_level_8=-100,
        )
        self.assertEqual(config.channel_length, 40)
        self.assertEqual(config.average_length, 60)
        self.assertEqual(config.oversold_level_8, -100)


class WaveTrendActionTest(unittest.TestCase):
    def _action(self, wt1: float, wt2: float) -> str | None:
        return wavetrend_action(
            wt1,
            wt2,
            overbought_level_1=40,
            oversold_level_1=-40,
            oversold_level_3=-50,
            oversold_level_5=-65,
            oversold_level_6=-75,
            oversold_level_7=-85,
            oversold_level_8=-100,
        )

    def test_preserves_all_four_source_long_regions(self) -> None:
        for wt1, wt2 in [(-44, -46), (-68, -70), (-90, -92), (-105, -110)]:
            with self.subTest(wt1=wt1, wt2=wt2):
                self.assertEqual(self._action(wt1, wt2), "LONG")

    def test_preserves_gaps_between_source_long_regions(self) -> None:
        for wt1, wt2 in [(-55, -57), (-79, -81)]:
            with self.subTest(wt1=wt1, wt2=wt2):
                self.assertIsNone(self._action(wt1, wt2))

    def test_reduces_only_on_overbought_bearish_ordering(self) -> None:
        self.assertEqual(self._action(45, 50), "REDUCE")
        self.assertIsNone(self._action(50, 45))


class RecommendedConfigTest(unittest.TestCase):
    def test_recommended_preset_is_loadable_and_consistent(self) -> None:
        path = Path(__file__).parents[1] / "configs" / "default.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        strategy = payload["strategy"]
        config = WaveTrendOversoldReboundGridConfig(
            **{
                **strategy,
                "instrument_id": InstrumentId.from_str(strategy["instrument_id"]),
                "bar_type": BarType.from_str(strategy["bar_type"]),
            },
        )
        self.assertEqual(config.bar_type.instrument_id, config.instrument_id)
        self.assertEqual(config.bar_type.spec.timedelta.total_seconds(), 15 * 60)
        self.assertGreater(config.channel_length, 0)
        self.assertGreater(config.average_length, 0)
        self.assertLessEqual(config.reduce_percent, 100.0)


# --- Strategy Refactor V3 contract -------------------------------------------------

import ast as _ast
import json as _json
from pathlib import Path as _Path
from types import MethodType as _MethodType
from types import SimpleNamespace as _NS
from unittest.mock import patch as _patch

import pytest

from nautilus_trader.model.enums import OrderSide as _Side

from strategies.wavetrend_oversold_rebound_grid import strategy as _module
from strategies.wavetrend_oversold_rebound_grid.strategy import WaveTrendOversoldReboundGrid as _Strategy
from strategies.wavetrend_oversold_rebound_grid.strategy import WaveTrendOversoldReboundGridConfig as _Config

_PACKAGE = _Path(__file__).resolve().parents[1]


def _v3_preset(name: str = "default") -> dict:
    return _json.loads((_PACKAGE / f"configs/{name}.json").read_text())


def _v3_config(**overrides):
    from nautilus_trader.model.data import BarType
    from nautilus_trader.model.identifiers import InstrumentId

    cfg = {**_v3_preset()["strategy"], **overrides}
    cfg["instrument_id"] = InstrumentId.from_str(cfg["instrument_id"])
    cfg["bar_type"] = BarType.from_str(cfg["bar_type"])
    return _Config(**cfg)


def _sizing_stub(**overrides):
    cfg = {**_v3_preset()["strategy"], **overrides}
    return _NS(
        config=_NS(**cfg), portfolio=object(), cache=object(),
        instrument=_NS(multiplier=2.0, min_quantity=0.01, min_notional=1.0,
                       make_qty=lambda raw, round_down: int(raw * 100) / 100),
    )


def _size(stub, *, equity=None, gross=0.0, reserved=0.0):
    snapshot = _NS(current_equity=equity or stub.config.initial_capital,
                   current_gross_exposure=gross, reserved_open_order_exposure=reserved)
    with _patch.object(_module, "account_exposure_snapshot", return_value=snapshot) as reader:
        result = _Strategy._qty(stub, 100.0)
    reader.assert_called_once_with(stub.portfolio, stub.cache, [stub.config.instrument_id],
                                   fallback_price=100.0)
    return result


def _event(capsys) -> dict:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("EDGE_EVENT ")]
    assert len(lines) == 1
    return _json.loads(lines[0].removeprefix("EDGE_EVENT "))


def test_sizing_approval_linear_in_leverage_with_contract_multiplier(capsys):
    cfg = _v3_preset()["strategy"]
    one = _size(_sizing_stub(leverage=1.0, max_equivalent_leverage=20.0))
    event = _event(capsys)
    two = _size(_sizing_stub(leverage=2.0, max_equivalent_leverage=20.0))
    _event(capsys)
    expected = cfg["initial_capital"] * cfg["order_fraction"] / (100.0 * 2.0)
    assert float(one) == pytest.approx(expected, abs=0.01)
    assert float(two) == pytest.approx(2 * expected, abs=0.01)
    assert event["event"] == "order_sizing.approved"
    assert event["strategy_slug"] == "wavetrend-oversold-rebound-grid"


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
    tree = _ast.parse((_PACKAGE / "strategy.py").read_text())
    calls = [n for n in _ast.walk(tree) if isinstance(n, _ast.Call)
             and isinstance(n.func, _ast.Name) and n.func.id == "capital_fraction_decision"]
    assert calls
    for call in calls:
        assert {"current_equity", "current_gross_exposure", "reserved_open_order_exposure",
                "max_equivalent_leverage"} <= {k.arg for k in call.keywords}
    names = {n.attr for n in _ast.walk(tree) if isinstance(n, _ast.Attribute)}
    assert not names & {"balance_total", "balance_free", "account_for_venue"}


@pytest.mark.parametrize("overrides", [
    {"order_fraction": 0.9, "max_total_exposure_fraction": 0.8},
    {"max_total_exposure_fraction": 1.5},
    {"leverage": 0.5},
    {"stop_loss_pct": 0.05},
    {"stop_loss_pct": 100.0},
    {"reduce_percent": 150.0},
])
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        _Strategy(_v3_config(**overrides))


def test_preset_loads_and_matches_venue_and_manifest():
    preset = _v3_preset()
    strategy = _Strategy(_v3_config())
    manifest = _json.loads((_PACKAGE / "marketplace.json").read_text())
    profile = manifest["execution_profile"]
    for venue in preset["backtest"]["venues"].values():
        assert strategy.config.initial_capital == venue["starting_balance"]
        assert strategy.config.leverage == venue.get("default_leverage", 1.0) == profile["default_leverage"]
    for variant in preset["backtest"].get("venue_variants", {}).values():
        for venue in variant.get("venues", {}).values():
            assert venue.get("default_leverage", 1.0) == strategy.config.leverage
    assert profile["maximum_supported_leverage"] >= strategy.config.leverage
    assert profile["shorting_required"] is False
    # Source sizing mapping: fixed 1 HYPE at median close 61.133 over 2026-05-22..2026-08-20, 100000 x leverage 10.
    assert strategy.config.leverage * strategy.config.order_fraction == pytest.approx(61.133 / 100000.0)
    assert strategy.config.order_fraction <= strategy.config.max_total_exposure_fraction <= 1
    definitions = {d["name"]: d for d in manifest["parameter_definitions"]}
    assert set(definitions) == set(preset["strategy"])
    for name in ("initial_capital", "leverage", "order_fraction", "max_equivalent_leverage"):
        assert definitions[name]["role"] == "public_runtime"
        assert definitions[name]["editable"] is True
    envelope = definitions["max_total_exposure_fraction"]
    assert envelope["role"] == "strategy_private" and envelope["editable"] is False
    assert definitions["stop_loss_pct"]["constraints"]["minimum"] > 0
    kinds = {c["kind"] for c in manifest["risk_controls"]}
    assert {"position_control", "risk_exit", "exception_protection", "shutdown"} <= kinds
    assert all(len(text) <= 256 for text in manifest["limitations"] + manifest["capabilities"])


# --- entry, partial reduce, stop, restart and latch behaviour ---------------------

_INSTR = "X-PERP.BINANCE"
_PCT = _v3_preset()["strategy"]["stop_loss_pct"]


def _mbar(high=101.0, low=99.0, close=100.0):
    f = lambda v: _NS(as_double=lambda: v)
    return _NS(bar_type="BT", high=f(high), low=f(low), close=f(close), open=f(close))


def _stub(*, long=False, avg=100.0, record=True, pending=False, values=(-110.0, -120.0), qty=1.5):
    calls = []
    live = {"long": long, "pending": pending, "values": values,
            "positions": [_NS(avg_px_open=avg, is_long=True, id="P-1",
                              quantity=_NS(as_double=lambda: 10.0))] if long and record else []}
    cfg = {**_v3_preset()["strategy"], "instrument_id": _INSTR}
    stub = _NS(
        id="S-1", signal_bar_type="BT",
        instrument=_NS(make_qty=lambda raw, round_down: _NS(as_double=lambda: raw, raw=raw)),
        config=_NS(**cfg),
        portfolio=_NS(is_net_long=lambda i: live["long"], is_net_short=lambda i: False),
        cache=_NS(positions_open=lambda **kw: live["positions"]),
        signal=_NS(update=lambda src: live["values"]),
        _exit_pending=False,
        _has_pending_orders=lambda: live["pending"],
        _qty=lambda price: qty,
        order_factory=_NS(market=lambda **kw: kw),
        submit_order=lambda order, position_id=None: calls.append(
            ("submit", order["order_side"], getattr(order["quantity"], "raw", order["quantity"]),
             order.get("reduce_only", False))),
        cancel_all_orders=lambda i: calls.append(("cancel",)),
        close_all_positions=lambda i, reduce_only: calls.append(("close", reduce_only)),
    )
    for name in ("_stop_hit", "_latch_exit", "_enter_long", "_reduce_long"):
        setattr(stub, name, _MethodType(getattr(_Strategy, name), stub))
    return stub, calls, live


def test_oversold_region_enters_sized_long_once():
    stub, calls, live = _stub()
    _Strategy._process_bar(stub, _mbar(), allow_orders=True)
    assert calls == [("submit", _Side.BUY, 1.5, False)]
    live.update(long=True, positions=[_NS(avg_px_open=100.0, is_long=True)])
    _Strategy._process_bar(stub, _mbar(), allow_orders=True)
    assert len(calls) == 1  # no add while long


def test_sizing_rejection_submits_nothing():
    stub, calls, _ = _stub(qty=None)
    _Strategy._process_bar(stub, _mbar(), allow_orders=True)
    assert calls == []


def test_overbought_reversal_reduces_reduce_only_from_actual_position():
    stub, calls, _ = _stub(long=True, values=(45.0, 50.0))
    _Strategy._process_bar(stub, _mbar(), allow_orders=True)
    assert calls == [("submit", _Side.SELL, 7.0, True)]


def test_long_stop_from_actual_fill_latches_until_flat():
    stub, calls, live = _stub(long=True, values=None)
    _Strategy._process_bar(stub, _mbar(low=100.0 - _PCT + 0.01), allow_orders=True)
    assert calls == []
    _Strategy._process_bar(stub, _mbar(low=100.0 - _PCT), allow_orders=True)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending
    live.update(long=False, positions=[], pending=True, values=(-110.0, -120.0))
    _Strategy._process_bar(stub, _mbar(), allow_orders=True)
    assert stub._exit_pending and not [c for c in calls if c[0] == "submit"]
    live.update(pending=False, values=None)
    _Strategy._process_bar(stub, _mbar(), allow_orders=True)
    assert not stub._exit_pending and not [c for c in calls if c[0] == "submit"]


def test_restart_rebuilds_stop_from_avg_px_open():
    stub, calls, _ = _stub(long=True, avg=200.0, values=None)
    _Strategy._process_bar(stub, _mbar(high=201.0, low=200.0 - 2 * _PCT + 0.5, close=199.0), allow_orders=True)
    assert calls == []
    _Strategy._process_bar(stub, _mbar(high=201.0, low=200.0 - 2 * _PCT, close=199.0), allow_orders=True)
    assert calls == [("cancel",), ("close", True)]


def test_restart_position_without_record_is_closed():
    stub, calls, _ = _stub(long=True, record=False, values=None)
    _Strategy._process_bar(stub, _mbar(), allow_orders=True)
    assert calls == [("cancel",), ("close", True)] and stub._exit_pending


def test_historical_bars_never_trade():
    stub, calls, _ = _stub(long=True, record=False)
    _Strategy._process_bar(stub, _mbar(), allow_orders=False)
    assert calls == []


def test_on_stop_cancels_and_closes_reduce_only():
    stub, calls, _ = _stub(long=True)
    _Strategy.on_stop(stub)
    assert calls == [("cancel",), ("close", True)]


if __name__ == "__main__":
    unittest.main()

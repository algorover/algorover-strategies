import unittest

from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId

from strategies.ar_mr_volume_anchor import ArMrVolumeAnchorRotation
from strategies.ar_mr_volume_anchor import ArMrVolumeAnchorRotationConfig


# Spellings the venue catalog derives from SOLUSDT-PERP.BINANCE.
_VENUE_INSTRUMENTS = {
    "BINANCE": "SOLUSDT-PERP.BINANCE",
    "OKX": "SOL-USDT-SWAP.OKX",
    "BYBIT": "SOLUSDT-LINEAR.BYBIT",
    "BITGET": "SOLUSDT-USDT-FUTURES.BITGET",
    "GATEIO": "SOL_USDT-PERP.GATEIO",
    "HYPERLIQUID": "SOL-USD-PERP.HYPERLIQUID",
    "DIGIFINEX": "SOLUSDTPERP.DIGIFINEX",
    "KRAKEN": "PF_SOLUSD.KRAKEN",
    "LIGHTER": "SOL-PERP.LIGHTER",
}


def _config(*instrument_ids: str) -> ArMrVolumeAnchorRotationConfig:
    ids = tuple(InstrumentId.from_str(instrument_id) for instrument_id in instrument_ids)
    bars = tuple(BarType.from_str(f"{instrument_id}-1-MINUTE-LAST-EXTERNAL") for instrument_id in instrument_ids)
    return ArMrVolumeAnchorRotationConfig(instrument_ids=ids, bar_types=bars)


class VenueConstructionTests(unittest.TestCase):
    def test_derived_single_venue_sol_constructs(self) -> None:
        for venue, instrument_id in _VENUE_INSTRUMENTS.items():
            with self.subTest(venue=venue):
                strategy = ArMrVolumeAnchorRotation(_config(instrument_id))
                self.assertEqual({str(instrument.venue) for instrument in strategy.config.instrument_ids}, {venue})

    def test_btc_and_eth_on_one_derived_venue_construct(self) -> None:
        strategy = ArMrVolumeAnchorRotation(_config("BTC_USDT-PERP.GATEIO", "ETH_USDT-PERP.GATEIO"))
        self.assertEqual(len(strategy.config.instrument_ids), 2)
        ArMrVolumeAnchorRotation(_config("PF_XBTUSD.KRAKEN"))
        ArMrVolumeAnchorRotation(_config("BTC-PERP.LIGHTER", "ETH-PERP.LIGHTER"))

    def test_two_venues_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "one venue is required"):
            ArMrVolumeAnchorRotation(_config("SOLUSDT-PERP.BINANCE", "SOL_USDT-PERP.GATEIO"))

    def test_unsupported_base_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "only BTC, ETH and SOL are supported"):
            ArMrVolumeAnchorRotation(_config("DOGE_USDT-PERP.GATEIO"))
        # 基础币只是前缀相同的 Lighter 合约不能被当成 SOL。
        for instrument_id in ("DOGE-PERP.LIGHTER", "SOLANA-PERP.LIGHTER"):
            with self.subTest(instrument_id=instrument_id):
                with self.assertRaisesRegex(ValueError, "only BTC, ETH and SOL are supported"):
                    ArMrVolumeAnchorRotation(_config(instrument_id))

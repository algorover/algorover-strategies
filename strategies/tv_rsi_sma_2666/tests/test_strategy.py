from nautilus_trader.model.data import BarType
from nautilus_trader.model.identifiers import InstrumentId
from strategies.tv_rsi_sma_2666.strategy import TvRsiSma2666Config

def test_config_uses_source_defaults():
 c=TvRsiSma2666Config(instrument_id=InstrumentId.from_str('BTCUSDT-PERP.BINANCE'),bar_type=BarType.from_str('BTCUSDT-PERP.BINANCE-1-DAY-LAST-EXTERNAL'))
 assert c.rsi_length==8 and c.ma_length==34 and c.trade_invert is False

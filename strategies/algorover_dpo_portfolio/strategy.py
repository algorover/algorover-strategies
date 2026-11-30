from .execution import BaseStrategy, BaseConfig

class ResearchConfig(BaseConfig, frozen=True, kw_only=True):
    pass

class ResearchStrategy(BaseStrategy):
    def __init__(self, config: ResearchConfig):
        super().__init__(config)

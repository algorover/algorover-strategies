"""Buffalo Volume Thrust strategy package."""

# Relative, not absolute: the Marketplace client installs a package into a
# directory named after its slug (buffalo_volume_thrust), not the directory it
# was authored in, so an absolute `strategies.buffalo...` import breaks on
# install.
from .strategy import Buffalo, BuffaloConfig

__all__ = ["Buffalo", "BuffaloConfig"]

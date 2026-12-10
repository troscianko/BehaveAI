# Vendored from the ByteTraX ultralytics fork (ultralytics 8.4.174 base) so the BYTETRAX
# tracker can run against pip ultralytics without shadowing it. Only the parent-package
# imports (..utils -> ultralytics.utils) were rewritten; algorithm code is unmodified.
from .bytetrax import BYTETRAX

__all__ = ("BYTETRAX",)

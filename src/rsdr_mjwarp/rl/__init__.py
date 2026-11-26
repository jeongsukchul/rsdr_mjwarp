# mjlab loads registered task packages (rsdr_mjwarp.tasks included) on its first import.
# Import it before any module of this package so that this does not happen while one of
# our modules is half-initialized (circular import).
import mjlab  # noqa: F401

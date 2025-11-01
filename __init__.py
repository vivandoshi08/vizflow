from .trace import Trace
from .compare import TraceDiff, LayerDiff
from .bottleneck import BottleneckAnalyzer, BottleneckReport, BottleneckIssue
from .timeline import TimelineData, TimelineEvent

__all__ = [
    "Trace",
    "TraceDiff", 
    "LayerDiff",
    "BottleneckAnalyzer",
    "BottleneckReport",
    "BottleneckIssue",
    "TimelineData",
    "TimelineEvent",
    "__version__",
]

try:
    from importlib.metadata import version, PackageNotFoundError
    try:
        __version__ = version("vizflow")
    except PackageNotFoundError:
        try:
            from ._version import __version__
        except:
            __version__ = "0.4.0"
except:
    try:
        from ._version import __version__
    except:
        __version__ = "0.4.0"

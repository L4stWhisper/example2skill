"""Local reconstruction of the GPU MODE (gpumode.com / KernelBot) scorer.

The package drives the *official* reference evaluator (``ref/eval.py`` +
``ref/utils.py`` + ``ref/<problem>/{task.py,reference.py}``) through the same
three-stage pipeline the platform uses (``test -> benchmark -> leaderboard``)
and reports the platform scoring quantity for ``ranking_by: last``:

    score = leaderboard_run["benchmark.0.mean"] / 1e9   # seconds

Nothing in this package talks to GPU MODE.  It is a local pre-flight check and
a local leaderboard proxy.
"""

from .config import Config, default_config
from .problems import PROBLEMS, Problem, list_problems, load_problem

__all__ = [
    "Config",
    "default_config",
    "PROBLEMS",
    "Problem",
    "list_problems",
    "load_problem",
]

__version__ = "0.1.0"

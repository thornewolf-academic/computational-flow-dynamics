"""Phase 2 Python Numerical Optimization Suite (6 solvers x 2 x 2 x 2 = 48 configs)."""

from .fftw_bridge import (
    HAS_FFTW32,
    HAS_FFTW64,
    FFTWPlanHandle,
    default_fftw_threads,
    execute_dst_inplace,
    get_fftw_plan,
)
from .solvers import (
    SOLVERS,
    USE_PARALLEL,
    SolverMetrics,
    SolverName,
    SolverPlan,
    build_solver_plan,
    run_numerical_solver,
    run_with_plan,
)

__all__ = [
    "FFTWPlanHandle",
    "HAS_FFTW32",
    "HAS_FFTW64",
    "SOLVERS",
    "SolverMetrics",
    "SolverName",
    "SolverPlan",
    "USE_PARALLEL",
    "build_solver_plan",
    "default_fftw_threads",
    "execute_dst_inplace",
    "get_fftw_plan",
    "run_numerical_solver",
    "run_with_plan",
]

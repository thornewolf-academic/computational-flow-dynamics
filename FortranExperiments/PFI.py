"""Compatibility entry point for the matched Python solver.

The implementation now lives in :mod:`PythonCFC`; keeping this file avoids
breaking commands that historically launched it from FortranExperiments.
"""

from PythonCFC.PFI import main


if __name__ == "__main__":
    main()

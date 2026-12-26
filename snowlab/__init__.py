"""PROJECT SNOW - atmospheric research simulator (computational research only)."""
import os as _os

# Parallelism comes from the research workers.  Without this, every linear-algebra call would start its own threads on all
# cores, ignore the CPU limit chosen by the user and slow small problems down.  Must run before NumPy is imported.
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")

__version__ = "1.0.0"

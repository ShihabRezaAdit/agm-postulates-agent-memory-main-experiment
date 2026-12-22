"""Output locations. Results never go into the starting code's folder.
AGM_RESULTS overrides the results folder (default: results_repro/ next to this file)."""
import os, shutil, time
HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.abspath(os.environ.get("AGM_RESULTS", os.path.join(HERE, "results_repro")))
TABLES = os.path.join(RESULTS, "tables")
FIGURES = os.path.join(RESULTS, "figures")
WORKERS = int(os.environ.get("AGM_WORKERS", "2"))


def safe_path(path):
    """Return path; if a file already exists there, move it aside first (never overwrite)."""
    if os.path.exists(path):
        stamp = time.strftime("%Y%m%d-%H%M%S")
        shutil.move(path, path + ".bak-" + stamp)
    return path

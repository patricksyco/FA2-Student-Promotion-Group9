"""Execute the notebook headlessly in place (same result as 'Run All' in VS Code)."""
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "FA2_Student_Promotion_ML.ipynb"
nb = nbformat.read(nb_path, as_version=4)
NotebookClient(nb, timeout=1200, kernel_name="python3",
               resources={"metadata": {"path": str(nb_path.parent)}}).execute()
nbformat.write(nb, nb_path)
print("executed", nb_path)

"""Make ../comms importable from the demo modules and notebook."""
import pathlib
import sys

COMMS = pathlib.Path(__file__).resolve().parent.parent / "comms"
if str(COMMS) not in sys.path:
    sys.path.insert(0, str(COMMS))

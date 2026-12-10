"""Neural decoders for quantum error correction.

BUILD is the root of every build output: $CASCADE_BUILD, else build in the working directory.
"""

import os
from pathlib import Path

BUILD = Path(os.environ.get("CASCADE_BUILD", "build")).resolve()

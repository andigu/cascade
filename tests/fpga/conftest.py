"""Shared fixtures of the FPGA tests.

Tests marked `cosim` need Verilator 5 and Icarus Verilog on PATH and take minutes; they run with
`pytest -m cosim` (on a cluster CPU node). The other tests need only numpy and da4ml.
"""

import pytest
from fpga_tools import environment


@pytest.fixture
def fpga_env(tmp_path):
    """An environment whose generated files and simulation builds go to tmp_path."""
    return environment(tmp_path / "build")

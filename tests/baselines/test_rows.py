"""Re-running a baseline sweep: a saved point stops the command; --resume adds new shots."""

import pytest
import sinter

from cascade.baselines.__main__ import main


def test_a_rerun_refuses_a_saved_point_and_resume_adds_shots(tmp_path):
    """A rerun of a matching sweep stops on a point that its rows file holds, and leaves the
    file as it was. With --resume, the point continues from its saved shots up to --max-shots."""
    out = tmp_path / "out"
    args = ["matching", "--d", "3", "--rounds", "3", "--p", "0.02", "--decoders", "pymatching",
            "--workers", "1", "--min-shots", "100", "--target-errors", "1000000",
            "--out", str(out)]  # fmt: skip
    main([*args, "--max-shots", "200"])
    rows = out / "rank_0.csv"
    before = rows.read_text()
    assert sum(s.shots for s in sinter.read_stats_from_csv_files(rows)) == 200
    with pytest.raises(SystemExit):
        main([*args, "--max-shots", "400"])
    assert rows.read_text() == before
    main([*args, "--max-shots", "400", "--resume"])
    assert sum(s.shots for s in sinter.read_stats_from_csv_files(rows)) == 400

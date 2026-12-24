import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from resume_workers import plan

NOW = dt.datetime(2026, 12, 25, 3, tzinfo=dt.timezone.utc)
LOG = "[JOB LAUNCHED] a pid=5\n"


def run(alive=True, log=LOG, **kw):
    j = {"name": "a", "status": "running", "attempts": 4, **kw}
    return j, plan([j], log, alive, NOW)[0]


def test_live_job_is_only_reattached():
    j, start = run()
    assert start and j["attempts"] == 3 and j["resume_only"]


def test_lost_job_without_retry_is_closed():
    assert run(alive=False)[0]["status"] == "failed"
    assert run(alive=False, attempts=3, resume_only=True)[0]["status"] == "failed"
    assert run(alive=False)[1] is False


def test_job_that_never_launched_can_start():
    j, start = run(alive=False, log="[JOB LAUNCHED] a_run2 pid=5\n")
    assert start and j["attempts"] == 3 and "resume_only" not in j


def test_retry_left_and_pending_stay():
    assert run(alive=False, attempts=3)[0]["status"] == "running"
    assert run(alive=False, status="pending", attempts=3)[0]["attempts"] == 3


def test_deadline_closes_and_closed_jobs_stay_closed():
    assert run(close_after="2026-12-25T09:00:00+07:00")[0]["status"] == "failed"
    assert run(close_after="2026-12-25T12:00:00+07:00")[0]["status"] == "running"
    for s in ("failed", "done", "on_hold"):
        j, start = run(status=s)
        assert not start and j["status"] == s and j["attempts"] == 4

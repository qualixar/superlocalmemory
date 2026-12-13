# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""macOS: keep launchd from slowing the daemon's disk reads.

A job that does not say what kind it is gets launchd's "light resource limits"
on disk bandwidth: the same random reads ran at 173/s under such a job and at
12,698/s once it said ``ProcessType: Interactive``. A process cannot lift that
limit on itself, and launchd reads a definition only when it loads the job. So
a daemon that finds its job written the old way adds the key, and when launchd
is what started it, has the job loaded again once.
"""

from __future__ import annotations

import logging
import os
import plistlib
import subprocess
import sys
from collections.abc import Callable, Mapping

logger = logging.getLogger("superlocalmemory.launchd_priority")

# Runs detached, after this process is gone: a job cannot reload itself.
_RELOAD = """
import os, subprocess, sys, time
domain, label, plist, pid = sys.argv[1:]
for _ in range(100):
    try:
        os.kill(int(pid), 0)
    except OSError:
        break
    time.sleep(0.1)
subprocess.run(["launchctl", "bootout", domain + "/" + label], capture_output=True)
for _ in range(20):
    if subprocess.run(["launchctl", "bootstrap", domain, plist], capture_output=True).returncode == 0:
        break
    time.sleep(0.5)
subprocess.run(["launchctl", "kickstart", domain + "/" + label], capture_output=True)
"""


def _mark_interactive(path) -> bool:
    """Add the key to the job file at ``path``; True when the file changed."""
    from superlocalmemory.cli import service_inventory

    definition = plistlib.loads(path.read_bytes())
    if "ProcessType" in definition:  # ours already, or the user's own choice
        return False
    definition["ProcessType"] = "Interactive"
    content = plistlib.dumps(definition, fmt=plistlib.FMT_XML, sort_keys=False)
    return service_inventory.write(path, content.decode())


def reload_if_throttled(
    environ: Mapping[str, str] | None = None,
    spawn: Callable[..., object] | None = None,
) -> bool:
    """True when this process should exit because launchd will start it again.

    Never raises: a job file we cannot read or write must not stop a start.
    """
    if sys.platform != "darwin":
        return False
    environ = os.environ if environ is None else environ
    try:
        from superlocalmemory.cli import daemon_supervisor

        reload = None
        for job in daemon_supervisor.jobs_for(None):
            if _mark_interactive(job.path) and environ.get("XPC_SERVICE_NAME") == job.name:
                reload = job
        if reload is None:
            return False
        (spawn or subprocess.Popen)(
            [sys.executable, "-I", "-c", _RELOAD, f"gui/{os.getuid()}",
             reload.name, str(reload.path), str(os.getpid())],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, start_new_session=True,
        )
    except Exception as exc:  # noqa: BLE001 - the daemon starts either way
        logger.warning("could not update the launchd job (%s); run `slm serve install` "
                       "to rewrite it", exc)
        return False
    logger.info("the launchd job slowed disk access; reloading it once as Interactive")
    return True

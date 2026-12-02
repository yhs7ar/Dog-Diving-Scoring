"""app_logging.py — durable application logs and crash diagnostics.

The GUI used to keep its history only in the Tk session-log widget.  When the
process died — including the native ZED/Argus crashes that can take the whole
desktop session with them — that history vanished.  This module gives the app
three independent trails:

* ``data/logs/app.log`` — rotating, ordinary Python logging (UI messages,
  pipeline stages, camera lifecycle, errors).
* ``data/logs/session_<timestamp>.log`` — the same output for one run, so a
  crash can be reported without hunting through rotated files.
* ``data/logs/crash.log`` — uncaught exceptions, Tk callback exceptions, worker
  thread exceptions, and :mod:`faulthandler` dumps for fatal signals
  (segfault/abort).  ``faulthandler`` is what leaves a usable stack behind when
  the interpreter itself dies.

Native C/C++ output is not visible to Python's ``sys.stderr``.  Because the ZED
SDK and Argus print their failures from native code, :func:`install_stdio_tee`
redirects file descriptors 1 and 2 through a small tee thread.  The terminal
still receives the output while ``native_<timestamp>.log`` receives the same
bytes, so an Argus "socket reset" is in the log after the crash.

The module is intentionally side-effect free on import.  ``setup_logging`` is
called once from ``app_gui.main``; tests that import the GUI do not create log
files or install global hooks.
"""

from __future__ import annotations

import atexit
import faulthandler
import logging
import logging.handlers
import os
import signal
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

from dog_diving.config import PROJECT_ROOT

#: All app logs live under ``<project>/data/logs``.  The launchers run from the
#: project root, but using the config's absolute root keeps this correct when the
#: module is imported from another directory (tests, IDE debugger).
LOG_DIR = PROJECT_ROOT / "data" / "logs"
APP_LOG_PATH = LOG_DIR / "app.log"
CRASH_LOG_PATH = LOG_DIR / "crash.log"

_APP_LOG_MAX_BYTES = 5 * 1024 * 1024
_APP_LOG_BACKUPS = 5

#: How much of each Python log record the console gets.  The file handler keeps
#: the full record (including logger name) so a post-mortem does not lose context.
_CONSOLE_FORMAT = "%(asctime)s %(levelname)-7s %(message)s"
_FILE_FORMAT = (
    "%(asctime)s %(levelname)-7s [%(process)d:%(threadName)s] "
    "%(name)s: %(message)s"
)


@dataclass
class LogSession:
    """Paths and handles that must stay alive for the process lifetime."""

    started_at: float = field(default_factory=time.time)
    app_log_path: Path = APP_LOG_PATH
    crash_log_path: Path = CRASH_LOG_PATH
    session_log_path: Path | None = None
    native_log_path: Path | None = None
    #: ``faulthandler`` writes directly to this file object.  Keep the reference:
    #: if it is garbage-collected the fatal-signal handler loses its destination.
    _crash_file: TextIO | None = field(default=None, repr=False)
    _native_file: Any | None = field(default=None, repr=False)
    _tee_installed: bool = False
    #: Windows only: the pre-redirect ``sys.stdout``/``sys.stderr`` objects.  Their
    #: descriptors now point at the tee pipe, so keep them alive but never write to
    #: them (flushing a console wrapper after redirect raises WinError 1).
    _old_streams: tuple[Any, Any] | None = field(default=None, repr=False)

    @property
    def timestamp(self) -> str:
        return time.strftime("%Y%m%d_%H%M%S", time.localtime(self.started_at))

    def log_paths(self) -> str:
        parts = [f"app={self.app_log_path}", f"crash={self.crash_log_path}"]
        if self.session_log_path is not None:
            parts.append(f"session={self.session_log_path}")
        if self.native_log_path is not None:
            parts.append(f"native={self.native_log_path}")
        return "; ".join(parts)


_session: LogSession | None = None
_hooks_installed = False


def _ensure_log_dir() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)


def _crash_text() -> str:
    """A compact header for anything written to the crash log."""
    return (
        f"\n{'=' * 78}\n"
        f"{time.strftime('%Y-%m-%d %H:%M:%S')} "
        f"pid={os.getpid()} thread={threading.current_thread().name}\n"
        f"{'=' * 78}\n"
    )


def write_crash(text: str, *, exc_info: bool = False) -> None:
    """Append ``text`` to the crash log and the configured logging system.

    Kept public so worker code can record a *non-fatal* problem in the same file
    the fatal-signal dumps go to.  Never raises: logging must not become the
    reason the app dies.
    """
    if not text:
        return
    try:
        if not LOG_DIR.exists():
            return
        with CRASH_LOG_PATH.open("a", encoding="utf-8") as fh:
            fh.write(_crash_text())
            fh.write(text)
            if not text.endswith("\n"):
                fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
    except Exception:  # noqa: BLE001 - diagnostics must never mask the real error
        pass
    try:
        logging.getLogger("dog_diving.crash").critical(text)
    except Exception:  # noqa: BLE001
        pass


def _format_exc(exc_type, exc, tb) -> str:
    return "".join(traceback.format_exception(exc_type, exc, tb))


def _sys_excepthook(exc_type, exc, tb) -> None:
    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc, tb)
        return
    text = (
        f"UNCAUGHT EXCEPTION\n"
        f"{_format_exc(exc_type, exc, tb)}"
    )
    write_crash(text)
    # Keep the normal terminal behaviour so an interactive run still shows it.
    sys.__excepthook__(exc_type, exc, tb)


def _thread_excepthook(args: Any) -> None:
    if args.exc_type is SystemExit:
        return
    text = (
        f"UNCAUGHT THREAD EXCEPTION in {getattr(args.thread, 'name', '?')}\n"
        f"{_format_exc(args.exc_type, args.exc_value, args.exc_traceback)}"
    )
    write_crash(text)
    try:
        threading.__excepthook__(args)  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        pass


def _unraisablehook(args: Any) -> None:
    text = (
        f"UNRAISABLE EXCEPTION in {getattr(args, 'object', '?')!r}\n"
        f"{_format_exc(args.exc_type, args.exc_value, args.exc_traceback)}"
    )
    write_crash(text)
    try:
        sys.__unraisablehook__(args)
    except Exception:  # noqa: BLE001
        pass


def install_exception_hooks() -> None:
    """Install process-wide hooks once.  Safe to call repeatedly."""
    global _hooks_installed
    if _hooks_installed:
        return
    sys.excepthook = _sys_excepthook
    if hasattr(threading, "excepthook"):
        threading.excepthook = _thread_excepthook  # type: ignore[assignment]
    if hasattr(sys, "unraisablehook"):
        sys.unraisablehook = _unraisablehook  # type: ignore[assignment]
    _hooks_installed = True


def install_tk_exception_handler(root: Any) -> None:
    """Route Tk callback exceptions to the crash log.

    Tk catches exceptions raised inside a widget callback and prints them to
    stderr; without this hook they never reach Python's ``excepthook``.  The
    handler keeps Tk alive, which is the desired behaviour for a scoring app:
    one bad review click must not close the whole session.
    """

    def _report(exc_type, exc, tb) -> None:
        text = (
            "TK CALLBACK EXCEPTION\n"
            f"{_format_exc(exc_type, exc, tb)}"
        )
        write_crash(text)
        try:
            # Match Tk's own behaviour: print the traceback, but keep the process
            # (and the mainloop) alive.  ``sys.stderr`` is the tee'd native stream
            # when logging setup ran, so this also reaches the log files.
            traceback.print_exception(exc_type, exc, tb, file=sys.stderr)
        except Exception:  # noqa: BLE001
            pass

    try:
        root.report_callback_exception = _report
    except Exception:  # noqa: BLE001
        logging.getLogger(__name__).exception("could not install Tk exception handler")


def _pump_pipe(pipe_fd: int, terminal_fd: int | None, native_file: Any) -> None:
    """Copy one redirected stdio pipe to the terminal and the native log."""
    try:
        with os.fdopen(pipe_fd, "rb", buffering=0) as pipe:
            while True:
                chunk = pipe.read(4096)
                if not chunk:
                    break
                if terminal_fd is not None:
                    try:
                        os.write(terminal_fd, chunk)
                    except OSError:
                        pass
                try:
                    native_file.write(chunk)
                    native_file.flush()
                except Exception:  # noqa: BLE001
                    pass
    except Exception:  # noqa: BLE001
        pass


def install_stdio_tee(*, enabled: bool = True, path: Path | None = None) -> None:
    """Tee native stdout/stderr (ZED, Argus, OpenCV) into a log file.

    ``sys.stderr`` replacement alone cannot see the ZED SDK's C++ output.  This
    duplicates file descriptors 1 and 2 through pipes and copies each stream to
    (a) the original terminal descriptor and (b) ``native_<timestamp>.log``.

    Disable with ``DD_LOG_TEE=0`` if a host's terminal does not tolerate the
    redirection.  On Windows the tee is off unless ``DD_LOG_TEE=1`` forces it:
    the console's ``sys.stdout``/``sys.stderr`` wrap console HANDLEs, and
    redirecting the CRT fds underneath them makes ``print()`` fail with
    ``WinError 1`` unless the Python streams are rebuilt (which this function
    does when forced).  The function is best-effort: failure falls back to
    ordinary Python logging.
    """
    global _session
    if not enabled or _session is None or _session._tee_installed:
        return
    # On Windows ``sys.stdout``/``sys.stderr`` wrap console HANDLEs, not just CRT
    # fds.  Replacing fd 1/2 underneath them makes the next ``print()`` raise
    # ``OSError [WinError 1]``: "Incorrect function".  The ZED/Argus native output
    # that motivates this tee only exists on the Linux/Jetson rig, so the tee is
    # opt-in on Windows via DD_LOG_TEE=1.
    _tee_env = os.environ.get("DD_LOG_TEE", "").strip().lower()
    if sys.platform == "win32" and _tee_env not in ("1", "true", "yes", "on"):
        logging.getLogger(__name__).info(
            "native stdio tee off on Windows (set DD_LOG_TEE=1 to force)")
        return
    if os.environ.get("DD_LOG_TEE", "1").strip().lower() in ("0", "false", "no", "off"):
        logging.getLogger(__name__).info("native stdio tee disabled by DD_LOG_TEE")
        return

    try:
        _ensure_log_dir()
        # Flush Python-level buffers BEFORE the descriptors move.  Afterwards the
        # old console wrappers point at a pipe and flushing them raises WinError 1.
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except Exception:  # noqa: BLE001
                pass
        native_path = path or (LOG_DIR / f"native_{_session.timestamp}.log")
        native_fp = native_path.open("ab", buffering=0)
        # Save terminal destinations before overwriting fd 1/2.
        try:
            original_stdout_fd = os.dup(1)
        except OSError:
            original_stdout_fd = None
        try:
            original_stderr_fd = os.dup(2)
        except OSError:
            original_stderr_fd = None

        out_r, out_w = os.pipe()
        err_r, err_w = os.pipe()
        os.dup2(out_w, 1)
        os.dup2(err_w, 2)
        os.close(out_w)
        os.close(err_w)

        threading.Thread(
            target=_pump_pipe,
            args=(out_r, original_stdout_fd, native_fp),
            name="stdio-tee-out",
            daemon=True,
        ).start()
        threading.Thread(
            target=_pump_pipe,
            args=(err_r, original_stderr_fd, native_fp),
            name="stdio-tee-err",
            daemon=True,
        ).start()

        # Windows: fd 1/2 now point at pipes, but the existing sys.stdout/sys.stderr
        # still wrap console handles.  Rebuild them on the redirected descriptors so
        # print() and logging write through the tee.  Assign handler.stream directly:
        # StreamHandler.setStream() flushes the OLD stream first, which now raises.
        if sys.platform == "win32":
            old_out, old_err = sys.stdout, sys.stderr
            try:
                sys.stdout = os.fdopen(
                    os.dup(1), "w",
                    encoding=getattr(old_out, "encoding", None) or "utf-8",
                    errors="replace", buffering=1,
                )
                sys.stderr = os.fdopen(
                    os.dup(2), "w",
                    encoding=getattr(old_err, "encoding", None) or "utf-8",
                    errors="replace", buffering=1,
                )
                for handler in logging.getLogger().handlers:
                    if isinstance(handler, logging.StreamHandler):
                        if getattr(handler, "stream", None) is old_out:
                            handler.stream = sys.stdout
                        elif getattr(handler, "stream", None) is old_err:
                            handler.stream = sys.stderr
                sys.__stdout__, sys.__stderr__ = sys.stdout, sys.stderr
                _session._old_streams = (old_out, old_err)
            except Exception:  # noqa: BLE001
                logging.getLogger(__name__).exception(
                    "could not rebuild sys.stdout/stderr after tee")

        _session.native_log_path = native_path
        _session._native_file = native_fp
        _session._tee_installed = True
        logging.getLogger(__name__).info("native stdio tee -> %s", native_path)
    except Exception:  # noqa: BLE001
        logging.getLogger(__name__).exception("could not install native stdio tee")


def setup_logging(
    *,
    log_dir: str | Path | None = None,
    level: int = logging.INFO,
    tee_native: bool = True,
) -> LogSession:
    """Configure file + console logging, crash dumps, and fatal-signal capture.

    Returns the :class:`LogSession` so callers can log its paths and pass the
    session to :func:`shutdown_logging`.
    """
    global _session
    if _session is not None:
        return _session

    global LOG_DIR, APP_LOG_PATH, CRASH_LOG_PATH
    if log_dir is not None:
        LOG_DIR = Path(log_dir)
    APP_LOG_PATH = LOG_DIR / "app.log"
    CRASH_LOG_PATH = LOG_DIR / "crash.log"
    _ensure_log_dir()

    started = time.time()
    stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(started))
    session = LogSession(
        started_at=started,
        app_log_path=APP_LOG_PATH,
        crash_log_path=CRASH_LOG_PATH,
        session_log_path=LOG_DIR / f"session_{stamp}.log",
    )

    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    # Remove only handlers this module may have installed previously; do not
    # touch a handler a host/test harness deliberately configured.
    for h in list(root_logger.handlers):
        if getattr(h, "_dd_app_logging", False):
            root_logger.removeHandler(h)

    fmt = logging.Formatter(_FILE_FORMAT)
    app_handler = logging.handlers.RotatingFileHandler(
        APP_LOG_PATH,
        maxBytes=_APP_LOG_MAX_BYTES,
        backupCount=_APP_LOG_BACKUPS,
        encoding="utf-8",
    )
    app_handler.setFormatter(fmt)
    app_handler._dd_app_logging = True  # type: ignore[attr-defined]
    root_logger.addHandler(app_handler)

    if session.session_log_path is not None:
        session_handler = logging.FileHandler(
            session.session_log_path, mode="a", encoding="utf-8"
        )
        session_handler.setFormatter(fmt)
        session_handler._dd_app_logging = True  # type: ignore[attr-defined]
        root_logger.addHandler(session_handler)

    console = logging.StreamHandler(stream=sys.stderr)
    console.setFormatter(logging.Formatter(_CONSOLE_FORMAT))
    console._dd_app_logging = True  # type: ignore[attr-defined]
    root_logger.addHandler(console)

    logging.captureWarnings(True)
    _session = session

    # A fatal signal (segfault/abort) writes the Python stacks to crash.log.
    try:
        crash_fp = CRASH_LOG_PATH.open("a", encoding="utf-8", buffering=1)
        faulthandler.enable(file=crash_fp, all_threads=True)
        session._crash_file = crash_fp
        if hasattr(signal, "SIGUSR1"):
            try:
                faulthandler.register(signal.SIGUSR1, file=crash_fp, all_threads=True)
            except (ValueError, OSError):
                pass
    except Exception:  # noqa: BLE001
        logging.getLogger(__name__).exception("could not enable faulthandler")

    install_exception_hooks()
    install_stdio_tee(enabled=tee_native)

    logging.getLogger("dog_diving").info(
        "logging started pid=%s python=%s platform=%s",
        os.getpid(), sys.version.replace("\n", " "), sys.platform,
    )
    logging.getLogger("dog_diving").info("log paths: %s", session.log_paths())
    return session


def shutdown_logging() -> None:
    """Flush and close the crash file and mark the session end."""
    global _session
    if _session is None:
        return
    try:
        logging.getLogger("dog_diving").info(
            "logging stopping pid=%s uptime=%.1fs", os.getpid(),
            time.time() - _session.started_at,
        )
    except Exception:  # noqa: BLE001
        pass
    try:
        faulthandler.disable()
    except Exception:  # noqa: BLE001
        pass
    try:
        if _session._crash_file is not None:
            _session._crash_file.flush()
            _session._crash_file.close()
            _session._crash_file = None
    except Exception:  # noqa: BLE001
        pass
    for h in list(logging.getLogger().handlers):
        if getattr(h, "_dd_app_logging", False):
            try:
                h.flush()
            except Exception:  # noqa: BLE001
                pass
    _session = None


def current_session() -> LogSession | None:
    """The active log session, or ``None`` when logging has not been set up."""
    return _session


@atexit.register
def _flush_at_exit() -> None:
    if _session is not None:
        try:
            logging.getLogger("dog_diving").info("atexit")
        except Exception:  # noqa: BLE001
            pass

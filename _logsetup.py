"""Console and HTTP request logging.

Line format: "2026-07-27 18:51:18 - <service> - LEVEL - message", the shape of
xiaozhi-server's logs, so the household's services tail together in one viewer.

install_request_logging(app, service) adds one line per request (method, path+query,
status, duration), its level from the status (5xx ERROR, 4xx WARN, else INFO).
"""
import time
from datetime import datetime


def make_logger(service: str):
    """Return a log(msg, level='INFO') function tagged with `service`."""
    def log(msg, level="INFO"):
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"{ts} - {service} - {level} - {msg}", flush=True)
    return log


def install_request_logging(app, service: str, log=None):
    """Attach FastAPI middleware logging one line per HTTP request/response.

    Format: "METHOD /path?query -> status (123ms)". Call this once, right after
    `app = FastAPI()`. Returns the logger (existing `log` if passed, otherwise a
    freshly made one) so callers can reuse it for their own log() calls.
    """
    log = log or make_logger(service)

    @app.middleware("http")
    async def _log_requests(request, call_next):
        start = time.perf_counter()
        path = request.url.path
        if request.url.query:
            path += "?" + request.url.query
        try:
            response = await call_next(request)
        except Exception as e:
            dur_ms = (time.perf_counter() - start) * 1000
            log(f"{request.method} {path} -> EXCEPTION {e!r} ({dur_ms:.0f}ms)", level="ERROR")
            raise
        dur_ms = (time.perf_counter() - start) * 1000
        status = response.status_code
        level = "ERROR" if status >= 500 else "WARN" if status >= 400 else "INFO"
        log(f"{request.method} {path} -> {status} ({dur_ms:.0f}ms)", level=level)
        return response

    return log

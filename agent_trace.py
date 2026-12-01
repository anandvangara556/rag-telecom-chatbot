"""Workflow step logging (agent PRD section 12). Logs actions, never LLM reasoning."""
import logging

import config

_logger = logging.getLogger("telecom_agent")
if not _logger.handlers:
    config.AGENT_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    _fh = logging.FileHandler(config.AGENT_LOG_FILE, encoding="utf-8")
    _fh.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    _logger.addHandler(_fh)
    _logger.setLevel(logging.INFO)
    _logger.propagate = False


class Trace(list):
    """Collects '[Tag] message' lines for one turn and mirrors them to logs/agent.log."""

    def step(self, tag: str, message: str) -> None:
        line = f"[{tag}] {message}"
        self.append(line)
        _logger.info(line)

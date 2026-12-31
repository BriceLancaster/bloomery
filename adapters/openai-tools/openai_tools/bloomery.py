# bloomery — an operating layer for local LLMs.
# Copyright (C) 2026 Brice Lancaster
#
# This program is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License, version 3, as
# published by the Free Software Foundation.
#
# This program is distributed in the hope that it will be useful, but WITHOUT
# ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
# FITNESS FOR A PARTICULAR PURPOSE. See the GNU Affero General Public License
# for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program. If not, see <https://www.gnu.org/licenses/>.
#
# Commercial licensing is available as an alternative to the AGPL — see
# LICENSING.md.

"""A small client for bloomery's native agent API.

Native rather than `/v1`: the adapter must own the prompt bytes exactly, and
`/v1` renders a chat itself, in the model's own format or, without one, as
plain `"role: content"` lines.
"""
import json
import urllib.error
import urllib.request

from .errors import BloomeryError


class BloomeryClient:
    def __init__(self, base_url: str, timeout: float = 600.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _post(self, path: str, payload: dict) -> dict:
        return self._request("POST", path, payload)

    def _request(self, method: str, path: str, payload: dict | None = None) -> dict:
        raw = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if raw is not None else {}
        req = urllib.request.Request(
            f"{self.base_url}{path}", data=raw, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                text = resp.read().decode("utf-8")
                return json.loads(text) if text else {}
        except urllib.error.HTTPError as exc:
            with exc:
                text = exc.read().decode("utf-8", errors="replace")
            try:
                body = json.loads(text)
            except json.JSONDecodeError:
                body = {"error": text}
            raise BloomeryError(exc.code, body) from exc
        except urllib.error.URLError as exc:
            detail = str(exc.reason) if exc.reason else str(exc)
            body = {"error": "connection_failed", "detail": detail}
            raise BloomeryError(503, body) from exc

    def create_agent(self, model: str, window_cap: int | None = None) -> str:
        payload: dict = {"model": model}
        if window_cap is not None:
            payload["window_cap"] = window_cap
        return self._post("/agents", payload)["id"]

    def infer(self, agent_id: str, prompt: str, max_tokens: int) -> dict:
        return self._post(f"/agents/{agent_id}/infer",
                          {"prompt": prompt, "max_tokens": max_tokens})

    def suspend(self, agent_id: str) -> None:
        self._post(f"/agents/{agent_id}/suspend", {})

    def delete_agent(self, agent_id: str) -> None:
        """`DELETE /agents/{id}` (bloomery `agent-delete-endpoint`, 2026-08-31):
        204 with no body when the agent existed, 404 `unknown_agent` when it
        did not. Unlike `suspend`, this frees the agent's window -- a parked
        agent keeps its budget, which is why suspend never solved the
        accumulation the 2026-09-07 dogfood hit."""
        self._request("DELETE", f"/agents/{agent_id}")

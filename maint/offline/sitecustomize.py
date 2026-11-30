"""Loaded when maint/offline is on PYTHONPATH: refuse every network connection except to this machine, so a
reproduction run cannot call a model or a web service by accident."""
import socket

_connect = socket.socket.connect


def _guard(self, address):
    host = address[0] if isinstance(address, tuple) else address
    if isinstance(host, str) and (host.startswith("127.") or host in ("localhost", "::1") or host.startswith("/")):
        return _connect(self, address)
    raise ConnectionRefusedError(f"offline run: connection to {address!r} refused")


socket.socket.connect = _guard

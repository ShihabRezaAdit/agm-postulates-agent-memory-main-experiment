"""Network guard for the package checks: every outgoing socket connection to a host that is not this machine is
refused and recorded. Installed before any package is imported, so neither the package nor a library it uses can
reach an outside service (telemetry, hosted model APIs, model downloads)."""
import ipaddress, socket

BLOCKED = []          # (host, port) of every refused attempt
_installed = False


def _local(host):
    if host in ("localhost", "", None):
        return True
    try:
        return ipaddress.ip_address(host.split("%")[0]).is_loopback
    except ValueError:
        return False      # a host name other than localhost: refused without resolving it


def install():
    global _installed
    if _installed:
        return
    orig_connect, orig_connect_ex, orig_create = socket.socket.connect, socket.socket.connect_ex, socket.create_connection

    def check(sock, address):
        if sock.family in (socket.AF_INET, socket.AF_INET6) and isinstance(address, tuple) and not _local(address[0]):
            BLOCKED.append((str(address[0]), address[1] if len(address) > 1 else None))
            raise ConnectionRefusedError(f"blocked by the package-check network guard: {address[0]}")

    def connect(self, address):
        check(self, address)
        return orig_connect(self, address)

    def connect_ex(self, address):
        check(self, address)
        return orig_connect_ex(self, address)

    def create_connection(address, *a, **k):
        if not _local(address[0]):
            BLOCKED.append((str(address[0]), address[1]))
            raise ConnectionRefusedError(f"blocked by the package-check network guard: {address[0]}")
        return orig_create(address, *a, **k)

    socket.socket.connect, socket.socket.connect_ex, socket.create_connection = connect, connect_ex, create_connection
    _installed = True

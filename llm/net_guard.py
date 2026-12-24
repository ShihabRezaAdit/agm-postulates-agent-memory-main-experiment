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


# ---------------------------------------------------------------- .env files
DOTENV_CALLS = []     # calls to python-dotenv's loaders, turned into no-ops
DOTENV_OPENS = []     # attempts to open a file named .env (or .env.*), refused
_dotenv_hook = False


def _is_env_file(path):
    import os
    try:
        name = os.path.basename(os.fsdecode(path))
    except (TypeError, ValueError):
        return False
    return name == ".env" or name.startswith(".env.")


def block_dotenv():
    """The package checks never read a .env file. litellm (imported by the A-Mem package) calls python-dotenv's
    load_dotenv() on import, which searches the parent folders of the installed package for a .env file (on ARCC2 it
    reached a shared project folder's .env of another user). Before any package is imported: python-dotenv's
    load_dotenv, dotenv_values and find_dotenv become no-ops (recorded in DOTENV_CALLS), and an audit hook refuses any
    open of a file named .env or .env.* by this process (recorded in DOTENV_OPENS)."""
    global _dotenv_hook
    import sys
    if not _dotenv_hook:
        def hook(event, args):
            if event == "open" and args and not isinstance(args[0], int) and _is_env_file(args[0]):
                DOTENV_OPENS.append(str(args[0]))
                raise PermissionError(f"blocked by the package-check guard: {args[0]} (.env files are never read)")
        sys.addaudithook(hook)
        _dotenv_hook = True
    try:
        import dotenv
        import dotenv.main
    except ImportError:
        return

    def load_dotenv(*a, **k):
        DOTENV_CALLS.append("load_dotenv")
        return False

    def dotenv_values(*a, **k):
        DOTENV_CALLS.append("dotenv_values")
        return {}

    def find_dotenv(*a, **k):
        DOTENV_CALLS.append("find_dotenv")
        return ""

    for mod in (dotenv, dotenv.main):
        mod.load_dotenv, mod.dotenv_values, mod.find_dotenv = load_dotenv, dotenv_values, find_dotenv

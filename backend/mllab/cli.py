"""Command line: `mllab serve | create-admin | add-user | set-password`."""

from __future__ import annotations

import argparse
import getpass
import sys

from .auth import Accounts, AuthError
from .config import get_settings
from .db import Database


def _read_password(from_stdin: bool) -> str:
    if from_stdin:
        return sys.stdin.readline().rstrip("\r\n")
    pw = getpass.getpass("Password: ")
    if pw != getpass.getpass("Repeat password: "):
        raise SystemExit("passwords do not match")
    return pw


def _accounts() -> Accounts:
    s = get_settings()
    s.ensure_dirs()
    return Accounts(Database(s.db_path), s.session_ttl_hours)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="mllab", description="ML Lab server and account management")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("serve", help="run the API + UI server")
    sp.add_argument("--host")
    sp.add_argument("--port", type=int)
    sp.add_argument("--reload", action="store_true", help="development auto-reload")

    sub.add_parser("doctor", help="check that every native dependency loads on this machine")

    for name, help_ in (("create-admin", "create an admin account"), ("add-user", "create a guest account"),
                        ("set-password", "change a password (logs out that user)")):
        a = sub.add_parser(name, help=help_)
        a.add_argument("username")
        a.add_argument("--password-stdin", action="store_true", help="read the password from stdin")

    args = p.parse_args(argv)
    if args.cmd == "serve":
        import uvicorn

        s = get_settings()
        host = args.host or s.host
        if host not in ("127.0.0.1", "::1", "localhost"):
            print(f"WARNING: listening on {host}. Make sure a firewall restricts who can reach it.", file=sys.stderr)
        uvicorn.run("mllab.server:create_app", factory=True, host=host, port=args.port or s.port,
                    reload=args.reload, proxy_headers=False, server_header=False, ws_max_size=1 << 20)
        return

    if args.cmd == "doctor":
        from .doctor import run

        raise SystemExit(run())

    acc = _accounts()
    try:
        if args.cmd in ("create-admin", "add-user"):
            role = "admin" if args.cmd == "create-admin" else "user"
            u = acc.create_user(args.username, _read_password(args.password_stdin), role)
            print(f"created {u.role} '{u.username}'")
        elif args.cmd == "set-password":
            acc.set_password(args.username, _read_password(args.password_stdin))
            print(f"password changed for '{args.username}'")
    except AuthError as e:
        raise SystemExit(f"error: {e}") from None


if __name__ == "__main__":
    main()

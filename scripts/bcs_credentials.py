#!/usr/bin/env python3
from __future__ import annotations

import argparse
import getpass
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bond_analyzer.secure_store import (
    BcsCredentials,
    CredentialStoreError,
    clear_bcs_credentials,
    keyring_available,
    load_bcs_credentials,
    save_bcs_credentials,
)


def _mask(secret: str) -> str:
    if len(secret) <= 8:
        return "*" * len(secret)
    return f"{secret[:4]}...{secret[-4:]}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Secure storage for BCS API token (system keyring).")
    subparsers = parser.add_subparsers(dest="command", required=True)

    set_parser = subparsers.add_parser("set", help="Save BCS token into secure keyring.")
    set_parser.add_argument("--kind", choices=["refresh", "access"], default="refresh")
    set_parser.add_argument("--client-id", default="trade-api-read")
    set_parser.add_argument("--token", default=None, help="Pass token directly. If omitted, prompt input.")

    subparsers.add_parser("show", help="Show stored BCS credentials (masked).")
    subparsers.add_parser("clear", help="Remove BCS credentials from keyring.")

    args = parser.parse_args()

    if args.command == "set":
        if not keyring_available():
            raise CredentialStoreError(
                "Системный keyring недоступен. Настройте backend (SecretService/Keychain/Credential Manager)."
            )
        token = args.token or getpass.getpass("BCS token: ").strip()
        if not token:
            raise CredentialStoreError("Пустой токен.")
        save_bcs_credentials(BcsCredentials(token=token, kind=args.kind, client_id=args.client_id))
        print(f"Saved {args.kind} token to keyring (service=moexbonds).")
        return 0

    if args.command == "show":
        creds = load_bcs_credentials()
        if creds is None:
            print("No stored BCS credentials found.")
            return 0
        print(f"kind={creds.kind}")
        print(f"client_id={creds.client_id}")
        print(f"token={_mask(creds.token)}")
        return 0

    if args.command == "clear":
        clear_bcs_credentials()
        print("BCS credentials cleared.")
        return 0

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except CredentialStoreError as err:
        print(f"Error: {err}")
        raise SystemExit(1) from err

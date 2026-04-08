#!/usr/bin/env python3
from __future__ import annotations

import argparse
import getpass
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bond_analyzer.secure_store import (  # noqa: E402
    BcsCredentials,
    CredentialStoreError,
    clear_bcs_credentials,
    keyring_available,
    list_bcs_credentials,
    load_bcs_credential_profile,
    save_bcs_credentials,
    set_default_bcs_credentials,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Secure storage for BCS API tokens (system keyring).")
    subparsers = parser.add_subparsers(dest="command", required=True)

    set_parser = subparsers.add_parser("set", help="Save or update a BCS token in secure keyring.")
    set_parser.add_argument("--profile", default=None, help="Stable profile id for update.")
    set_parser.add_argument("--name", default=None, help="Human-readable profile name.")
    set_parser.add_argument("--kind", choices=["refresh", "access"], default="refresh")
    set_parser.add_argument("--client-id", default="trade-api-read")
    set_parser.add_argument("--token", default=None, help="Pass token directly. If omitted, prompt input.")
    set_parser.add_argument("--default", action="store_true", help="Mark this profile as the default one.")

    subparsers.add_parser("list", help="List stored BCS credentials (masked).")

    show_parser = subparsers.add_parser("show", help="Show one stored BCS profile (masked).")
    show_parser.add_argument("--profile", default=None, help="Profile id. If omitted, show default profile.")

    clear_parser = subparsers.add_parser("clear", help="Remove one BCS profile or wipe all stored profiles.")
    clear_parser.add_argument("--profile", default=None, help="Profile id to delete. Omit to clear all profiles.")

    default_parser = subparsers.add_parser("default", help="Set default BCS profile.")
    default_parser.add_argument("profile", help="Profile id to mark as default.")

    args = parser.parse_args()

    if args.command == "set":
        if not keyring_available():
            raise CredentialStoreError(
                "Системный keyring недоступен. Настройте backend (SecretService/Keychain/Credential Manager)."
            )
        token = args.token or getpass.getpass("BCS token: ").strip()
        if not token:
            raise CredentialStoreError("Пустой токен.")
        profile_id = save_bcs_credentials(
            BcsCredentials(token=token, kind=args.kind, client_id=args.client_id),
            profile_id=args.profile,
            profile_name=args.name,
            set_default=args.default,
        )
        print(f"Saved {args.kind} token to keyring (service=moexbonds, profile={profile_id}).")
        return 0

    if args.command == "list":
        profiles = list_bcs_credentials()
        if not profiles:
            print("No stored BCS credentials found.")
            return 0
        for profile in profiles:
            default_mark = " [default]" if profile.is_default else ""
            print(
                f"{profile.profile_id}{default_mark}: "
                f"name={profile.name!r} source={profile.source} kind={profile.credentials.kind} "
                f"client_id={profile.credentials.client_id} token={profile.masked_token}"
            )
        return 0

    if args.command == "show":
        profile = load_bcs_credential_profile(profile_id=args.profile)
        if profile is None:
            print("No stored BCS credentials found.")
            return 0
        print(f"profile_id={profile.profile_id}")
        print(f"name={profile.name}")
        print(f"source={profile.source}")
        print(f"default={profile.is_default}")
        print(f"kind={profile.credentials.kind}")
        print(f"client_id={profile.credentials.client_id}")
        print(f"token={profile.masked_token}")
        return 0

    if args.command == "clear":
        clear_bcs_credentials(profile_id=args.profile)
        if args.profile:
            print(f"BCS credentials cleared for profile={args.profile}.")
        else:
            print("All BCS credentials cleared.")
        return 0

    if args.command == "default":
        set_default_bcs_credentials(args.profile)
        print(f"Default BCS profile set to {args.profile}.")
        return 0

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except CredentialStoreError as err:
        print(f"Error: {err}")
        raise SystemExit(1) from err

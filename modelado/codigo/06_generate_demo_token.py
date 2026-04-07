from __future__ import annotations

import argparse

from path_utils import ensure_repo_root_on_path

ensure_repo_root_on_path()

from agent_app.security import create_token


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Genera un JWT demo para el agente Ferreycorp.")
    parser.add_argument("--role", default="admin", choices=["commercial", "marketing", "admin"])
    parser.add_argument("--user", default="demo-user")
    args = parser.parse_args()
    print(create_token(sub=args.user, role=args.role))

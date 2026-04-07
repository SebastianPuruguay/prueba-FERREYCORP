from __future__ import annotations

from path_utils import ensure_repo_root_on_path

ensure_repo_root_on_path()

from agent_app.loader import load_agent_data


if __name__ == "__main__":
    counts = load_agent_data()
    print("Carga completada del agente:")
    for table, total in counts.items():
        print(f"- {table}: {total}")

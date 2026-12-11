"""Launch the two API services with local or VMware endpoints."""
import argparse
import os
from pathlib import Path
import socket
import subprocess
import sys

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("profile", choices=("local", "vm"))
    parser.add_argument("--host", default="192.168.56.100", help="VM address for the vm profile")
    args = parser.parse_args()
    config = dotenv_values(ROOT / ".env")
    mongo = config.get("MONGO_URL")
    if not mongo:
        raise SystemExit("MONGO_URL is missing from .env")
    if args.profile == "vm":
        if "127.0.0.1" not in mongo and "localhost" not in mongo:
            raise SystemExit("MONGO_URL is not a local address; adjust it manually instead of guessing.")
        mongo = mongo.replace("127.0.0.1", args.host).replace("localhost", args.host)
    env = os.environ.copy()
    env.update({
        "MILVUS_URL": f"http://{args.host}:19530" if args.profile == "vm" else config.get("MILVUS_URL", "http://127.0.0.1:19530"),
        "MINIO_ENDPOINT": f"{args.host}:9000" if args.profile == "vm" else config.get("MINIO_ENDPOINT", "127.0.0.1:9000"),
        "MONGO_URL": mongo,
        "PYTHONIOENCODING": "utf-8",
    })
    for port in (8000, 8001):
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", port)) == 0:
                raise SystemExit(f"Port {port} is already in use; stop the existing service first.")
    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    services = [("import", "app.import_process.api.import_service:app", 8000),
                ("query", "app.query_process.api.query_service:app", 8001)]
    started = []
    try:
        for name, target, port in services:
            with (logs / f"profile-{name}.log").open("ab") as log:
                proc = subprocess.Popen(
                    [sys.executable, "-m", "uvicorn", target, "--host", "127.0.0.1", "--port", str(port)],
                    cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                started.append(proc)
            print(f"Started {name}: pid={proc.pid}, port={port}")
    except Exception:
        for proc in started:
            proc.terminate()
        raise
    print(f"Profile: {args.profile}; startup may take a little time.")
    print("Import: http://127.0.0.1:8000/import.html")
    print("Query:  http://127.0.0.1:8001/query.html")
    print("Logs:   logs/profile-import.log and logs/profile-query.log")


if __name__ == "__main__":
    main()

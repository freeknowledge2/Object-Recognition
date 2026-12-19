"""python -m webapp [--host 127.0.0.1] [--port 8000] [--device cpu|cuda]"""
import argparse

import uvicorn

from webapp.server import create_app


def main():
    ap = argparse.ArgumentParser(description="Model test bench for the STL-10 classifiers")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--device", default=None, help="cpu or cuda (default: cuda if available)")
    a = ap.parse_args()
    print(f"Model test bench: http://{a.host}:{a.port}")
    uvicorn.run(create_app(a.device), host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()

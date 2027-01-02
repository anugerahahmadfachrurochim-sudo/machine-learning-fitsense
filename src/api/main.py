import os

import uvicorn


def resolve_port() -> int:
    raw = os.getenv("PORT", "8082").strip()
    return int(raw) if raw else 8082


def main() -> None:
    uvicorn.run("src.api.app:app", host="0.0.0.0", port=resolve_port(), reload=False)


if __name__ == "__main__":
    main()


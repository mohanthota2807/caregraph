import urllib.request, webbrowser, threading
from db import DATA, start

url = "http://127.0.0.1:8787"


def running():
    try:
        with urllib.request.urlopen(url + "/api/metrics", timeout=2) as r:
            return r.status == 200
    except OSError:
        return False


if __name__ == "__main__":
    if not running():
        if not (DATA / "metrics.json").exists():
            raise SystemExit("Follow README.md to fetch data and train first.")
        start()
        import uvicorn
        from app import app

        threading.Timer(2, webbrowser.open, args=[url]).start()
        uvicorn.run(app, host="127.0.0.1", port=8787)
    else:
        webbrowser.open(url)

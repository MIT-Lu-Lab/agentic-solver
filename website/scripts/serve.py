"""Run the local preview with automatic builds and browser reloads."""
import mimetypes
import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
INPUTS = ("scripts/build.py", "problems.json", "articles/*.html", "templates/*.html",
          "art/*.svg", "data/*.csv", "data/*.json", "static/**/*")

RELOAD = b"""<script>
(() => {
  async function check() {
    if (document.hidden) return;
    try {
      const response = await fetch("/__version", {cache: "no-store"});
      if (response.ok && await response.text() !== "VERSION") location.reload();
    } catch { /* Retry when the preview server is back. */ }
  }
  setInterval(check, 1000);
  document.addEventListener("visibilitychange", check);
  window.addEventListener("pageshow", check);
})();
</script>"""


def inputs():
    return {p: p.stat().st_mtime_ns for pattern in INPUTS for p in ROOT.glob(pattern) if p.is_file()}


def build():
    subprocess.run([sys.executable, ROOT / "scripts/build.py"], check=True)
    # Keep serving the last successful build while build.py replaces site/.
    version = str(time.time_ns()).encode()
    files = {"/__version": ("text/plain", version)}
    for path in SITE.rglob("*"):
        if not path.is_file():
            continue
        data = path.read_bytes()
        if path.suffix == ".html":
            script = RELOAD.replace(b"VERSION", version)
            data = data.replace(b"</body>", script + b"\n</body>")
        mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        files["/" + path.relative_to(SITE).as_posix()] = (mime, data)
    return files


class Preview(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urlsplit(self.path)
        path = unquote(url.path)
        # Keep bookmarks to the retired layout working in the local preview.
        if path == "/new.html" or (path.startswith("/new-") and path.endswith(".html")):
            target = "/index.html" if path == "/new.html" else "/" + path.removeprefix("/new-")
            if target in self.server.files:
                self.send_response(302)
                self.send_header("Location", target + ("?" + url.query if url.query else ""))
                self.end_headers()
                return
        if path.endswith("/"):
            path += "index.html"
        item = self.server.files.get(path)
        if item is None:
            self.send_error(404)
            return
        mime, data = item
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if self.command == "GET":
            self.wfile.write(data)

    do_HEAD = do_GET

    def log_request(self, *args):
        if self.path != "/__version":
            super().log_request(*args)


def main():
    with ThreadingHTTPServer(("127.0.0.1", 8000), Preview) as server:
        previous = inputs()
        server.files = build()
        Thread(target=server.serve_forever, daemon=True).start()
        print("Preview at http://localhost:8000/ (Ctrl+C to stop)", flush=True)
        while True:
            time.sleep(0.5)
            try:
                current = inputs()
                if current != previous:
                    previous = current
                    server.files = build()
            except (OSError, subprocess.CalledProcessError) as exc:
                print(f"Keeping the previous preview: {exc}", file=sys.stderr)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass

import os
import time
from http.server import SimpleHTTPRequestHandler, HTTPServer

LOG_DIR = os.path.join(os.path.dirname(__file__), "recordings")
LIVE_LOG_FILE = os.path.join(LOG_DIR, "api_calls_current.log")

HTML = """
<!DOCTYPE html>
<html lang=\"en\">
<head>
  <meta charset=\"utf-8\" />
  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\" />
  <title>API Calls</title>
  <style>
    body { font-family: -apple-system, system-ui, Arial, sans-serif; margin: 0; }
    header { position: sticky; top: 0; background: #111827; color: white; padding: 10px 16px; }
    .container { padding: 12px 16px; }
    pre { background: #0b1020; color: #e5e7eb; padding: 12px; border-radius: 8px; max-height: 80vh; overflow: auto; }
    .muted { color: #9ca3af; font-size: 12px; }
    .controls { margin: 8px 0; display: flex; gap: 8px; align-items: center; }
    button { padding: 6px 10px; border: 1px solid #374151; background: #1f2937; color: #e5e7eb; border-radius: 6px; cursor: pointer; }
    button:hover { background: #374151; }
    input[type=checkbox] { transform: scale(1.2); }
  </style>
  <script>
    let autoScroll = true;
    async function fetchLog() {
      const res = await fetch('/log');
      const text = await res.text();
      const pre = document.getElementById('log');
      pre.textContent = text;
      if (autoScroll) pre.scrollTop = pre.scrollHeight;
    }
    function toggleScroll(checkbox) { autoScroll = checkbox.checked; }
    setInterval(fetchLog, 1000);
    window.onload = fetchLog;
  </script>
  </head>
  <body>
    <header>
      <div>OpenAI API Call Log</div>
      <div class=\"muted\">Reading: recordings/api_calls_current.log (updates every 1s)</div>
    </header>
    <div class=\"container\">
      <div class=\"controls\">
        <label><input type=\"checkbox\" checked onchange=\"toggleScroll(this)\"/> Auto-scroll</label>
        <button onclick=\"fetchLog()\">Refresh</button>
      </div>
      <pre id=\"log\">Loading…</pre>
    </div>
  </body>
  </html>
"""


class Handler(SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/' or self.path == '/index.html':
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.end_headers()
            self.wfile.write(HTML.encode('utf-8'))
            return
        if self.path == '/log':
            try:
                if not os.path.exists(LIVE_LOG_FILE):
                    content = 'Log file not found. Start run_stt.py with API_LOG=1.'
                else:
                    with open(LIVE_LOG_FILE, 'r', encoding='utf-8') as f:
                        content = f.read()
            except Exception as e:
                content = f'Error reading log: {e}'
            self.send_response(200)
            self.send_header('Content-Type', 'text/plain; charset=utf-8')
            self.end_headers()
            self.wfile.write(content.encode('utf-8'))
            return
        return super().do_GET()


def main():
    port = int(os.getenv('API_LOG_PORT', '8765'))
    os.makedirs(LOG_DIR, exist_ok=True)
    with HTTPServer(('0.0.0.0', port), Handler) as httpd:
        print(f"API log server running on http://localhost:{port} (serving {LIVE_LOG_FILE})")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nStopping API log server…")


if __name__ == '__main__':
    main()



"""在 V6 主機啟動本機網站，不會啟動、停止或重新設定 V6。"""
from __future__ import annotations

import argparse
import http.client
import json
import math
import os
import re
import secrets
import shutil
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "01_網站前端" / "web"
sys.path.insert(0, str(ROOT / "02_語音服務"))
import speech_api as speech

V6_PORT = 8001
HOST = "127.0.0.1"
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
         ".css": "text/css; charset=utf-8", ".glb": "model/gltf-binary", ".png": "image/png",
         ".svg": "image/svg+xml", ".md": "text/plain; charset=utf-8", ".json": "application/json"}
STATIC = {
    "/" + path.relative_to(WEB).as_posix(): path
    for path in WEB.rglob("*")
    if path.is_file() and path.suffix in TYPES and path.resolve().is_relative_to(WEB.resolve())
}


def ask_v6(question):
    """Only ChatRequest.question is allowed. Never replay a failed inference."""
    conn = http.client.HTTPConnection(HOST, V6_PORT, timeout=55)
    try:
        conn.request("POST", "/chat", json.dumps({"question": question}, ensure_ascii=False).encode("utf-8"),
                     {"Content-Type": "application/json", "Accept": "application/json", "Connection": "close"})
        response = conn.getresponse()
        if response.status != 200:
            return 502, {"error": f"V6 回應 HTTP {response.status}，請確認 8001 的問答服務。"}
        data = json.loads(response.read(2 * 1024 * 1024))
    except TimeoutError:
        return 504, {"error": "V6 回應逾時，請稍後再試。"}
    except (OSError, http.client.HTTPException):
        return 503, {"error": "連不到 8001，請確認同一台電腦上的 V6 已顯示 QA ready。"}
    except (ValueError, RecursionError):
        return 502, {"error": "V6 未回傳有效的 JSON。"}
    finally:
        conn.close()
    if not isinstance(data, dict) or data.get("success") is not True:
        return 502, {"error": "V6 未成功回答，請查看 V6 視窗。"}
    answer = data.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        return 502, {"error": "V6 沒有提供可朗讀的答案。"}
    stats = {}
    for key, name in (("answer_source", "source"), ("api_mode", "mode")):
        value = data.get(key)
        if isinstance(value, str) and re.fullmatch(r"[\w .+:/-]{1,60}", value):
            stats[name] = value
    for key, name in (("faq_accepted", "faq"), ("cache_hit", "cache")):
        if isinstance(data.get(key), bool):
            stats[name] = data[key]
    def measured(number):
        return type(number) in (int, float) and 0 <= number < 1e12 and math.isfinite(number)
    if measured(data.get("latency_seconds")):
        stats["latency"] = data["latency_seconds"]
    stages = data.get("stage_timings")
    if isinstance(stages, dict):
        metrics = {k: v for k, v in list(stages.items())[:30] if re.fullmatch(r"[\w.-]{1,45}", k) and measured(v)}
        if metrics:
            stats["stages"] = metrics
    return 200, {"answer": answer.strip(), "stats": stats}


class WebsiteHandler(BaseHTTPRequestHandler):
    server_version = "SCU-Local/1.0"

    def log_message(self, *args):
        pass  # Do not store user questions or audio.

    def send_headers(self, code, content_type, length):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-store" if self.path.startswith("/api/") else "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()

    def reply(self, code, result):
        buf = json.dumps(result, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_headers(code, "application/json; charset=utf-8", len(buf))
        if self.command != "HEAD":
            self.wfile.write(buf)

    def local_request(self):
        port = self.server.server_port
        host = self.headers.get("Host", "")
        origin = self.headers.get("Origin")
        return (host in {f"{HOST}:{port}", f"localhost:{port}"} and
                (origin is None or origin == "http://" + host) and
                self.headers.get("Sec-Fetch-Site") not in {"cross-site", "same-site"})

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        if not self.local_request():
            return self.reply(403, {"error": "僅允許本機網站。"})
        path = urlsplit(self.path).path
        if path == "/api/speech":
            return self.reply(200, speech.status())
        if path == "/api/site":
            return self.reply(200, {"app": "scu-v6-local", "v6_port": V6_PORT})
        asset = STATIC.get("/index.html" if path == "/" else path)
        if not asset:
            return self.reply(404, {"error": "找不到此資源。"})
        try:
            with asset.open("rb") as source:
                self.send_headers(200, TYPES[asset.suffix], os.fstat(source.fileno()).st_size)
                if self.command != "HEAD":
                    shutil.copyfileobj(source, self.wfile, 256 * 1024)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return

    def do_POST(self):
        if not self.local_request():
            return self.reply(403, {"error": "僅允許本機網站。"})
        try:
            if self.path == "/api/speech/warm":
                if not speech.status()["configured"]:
                    return self.reply(200, {"warmed": 0})
                return self.reply(200, speech.speech_pool.warm(speech.speech_settings()))
            if self.path not in {"/api/chat", "/api/speech"}:
                return self.reply(404, {"error": "沒有這個服務。"})
            if self.headers.get_content_type() != "application/json":
                return self.reply(415, {"error": "請送出 JSON。"})
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 65536:
                return self.reply(400, {"error": "訊息長度不正確。"})
            body = json.loads(self.rfile.read(size))
            if not isinstance(body, dict):
                raise ValueError
            if self.path == "/api/chat":
                question = body.get("message")
                if not isinstance(question, str) or not 1 <= len(question.strip()) <= 4000:
                    return self.reply(400, {"error": "請輸入 1 至 4,000 字的問題。"})
                return self.reply(*ask_v6(question.strip()))
            state = speech.status()
            if not state["configured"]:
                return self.reply(503, {"error": state["message"]})
            return self.reply(200, speech.speak(body.get("sentences")))
        except speech.SpeechError as exc:
            return self.reply(exc.status, {"error": str(exc)})
        except (ValueError, RecursionError):
            return self.reply(400, {"error": "請確認輸入格式。"})
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return
        except Exception:
            return self.reply(502, {"error": "服務暫時無法使用，請確認設定。"})

    def setup(self):
        super().setup()
        self.connection.settimeout(65)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=os.getenv("SCU_SITE_PORT", "3000"))
    parser.add_argument("--no-browser", action="store_true", default=os.getenv("SCU_NO_BROWSER") == "1")
    parser.add_argument("--stop", action="store_true")
    args = parser.parse_args()
    if args.port == V6_PORT or not 1024 <= args.port <= 65535:
        parser.error("網站請使用 1024 到 65535 之間的連接埠，避開 8001。")
    signal = ROOT / f".stop-{args.port}"
    if args.stop:
        if signal.is_symlink():
            raise SystemExit("停止訊號路徑無效。")
        signal.write_text(secrets.token_hex(16), encoding="ascii")
        print("已通知此資料夾的網站結束。V6 繼續運作。")
        return
    for required in ("/index.html", "/app.js", "/app.css", "/models/professor.glb",
                     "/models/professor-su-hands-20261203.glb"):
        if required not in STATIC:
            raise SystemExit("缺少網站檔案，請完整解壓縮：" + required)
    try:
        httpd = ThreadingHTTPServer((HOST, args.port), WebsiteHandler)
    except OSError:
        raise SystemExit(f"無法使用連接埠 {args.port}。請關閉重複的網站，或改用 python server.py --port 3001。")
    url = f"http://{HOST}:{args.port}/"
    print("資科萬事通  |  遠端部署版", flush=True)
    print("網站", url, "  問答", f"http://{HOST}:{V6_PORT}/chat", flush=True)
    print("保留這個視窗。按 Ctrl+C 即可結束網站，不會停止凱比或 V6。", flush=True)
    def current_signal():
        return signal.read_bytes() if signal.is_file() else None
    previous = current_signal()
    with httpd:
        httpd.timeout = 0.5
        if not args.no_browser:
            threading.Timer(0.4, webbrowser.open, args=(url,)).start()
        try:
            while current_signal() == previous:
                httpd.handle_request()
        except KeyboardInterrupt:
            pass
        finally:
            speech.speech_pool.close()


if __name__ == "__main__":
    main()

"""獨立檢查資科萬事通 API。只讀取 /health，不呼叫 /chat。"""

import argparse
import http.client
import json
import os
import sys
import time
from urllib.parse import urlsplit


API_URL = "http://127.0.0.1:8001"
TIMEOUT = 5


def check_api(base_url):
    target = urlsplit(base_url.strip())
    if (target.scheme not in ("http", "https") or not target.hostname
            or target.username is not None or target.query or target.fragment
            or target.path.rstrip("/") not in ("", "/health")):
        raise ValueError("請提供 API 根網址，例如 http://127.0.0.1:8001")

    client = http.client.HTTPSConnection if target.scheme == "https" else http.client.HTTPConnection
    conn = client(target.hostname, target.port, timeout=TIMEOUT)
    print(f"測試 GET {target.scheme}://{target.netloc}/health")
    if target.hostname in ("127.0.0.1", "localhost", "::1"):
        print("這個位址指向執行本檔的電腦。")
    start = time.perf_counter()
    try:
        conn.request("GET", "/health", headers={"Accept": "application/json", "Connection": "close"})
        response = conn.getresponse()
        print(f"[已連線] 收到 HTTP {response.status}")
        if not 200 <= response.status < 300:
            print("服務有回應，但健康檢查未通過。請確認網址與伺服器狀態。")
            return 2

        try:
            data = json.loads(response.read(65536))
        except ValueError:
            data = None
        if not isinstance(data, dict):
            print("服務可連線，但回應格式不是預期的 JSON 物件，無法確認 API 狀態。")
            return 2
        fields = ("status", "ready", "qa_ready", "ok", "success")
        for key in fields:
            value = data.get(key)
            if isinstance(value, (bool, str, int)):
                print(f"  {key} = {value!r}"[:100])
        status = str(data.get("status", "")).strip().lower()
        if (any(data.get(key) is False for key in fields)
                or status in {"loading", "starting", "initializing", "not_ready", "error", "unhealthy"}):
            print("服務可連線，但回報尚未就緒或發生錯誤。")
            return 2
        print("[連線成功] /health 回應成功。未測試模型問答。")
        return 0
    except ConnectionRefusedError:
        print("[連線失敗] 連線被拒絕，請確認目標電腦的 API 是否正在監聽指定連接埠。")
    except TimeoutError:
        print(f"[逾時] 等待超過 {TIMEOUT} 秒，未取得完整回應。")
    except (OSError, http.client.HTTPException) as exc:
        print(f"[檢查失敗] {exc}")
    finally:
        conn.close()
        print(f"耗時 {(time.perf_counter() - start) * 1000:.0f} 毫秒")
    return 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=API_URL, help="API 根網址，預設為 %(default)s")
    args = parser.parse_args()
    try:
        result = check_api(args.url)
    except ValueError as exc:
        print(f"網址錯誤：{exc}")
        result = 2
    if os.name == "nt" and len(sys.argv) == 1 and sys.stdin and sys.stdin.isatty():
        try:
            input("\n按 Enter 結束…")
        except EOFError:
            pass
    sys.exit(result)

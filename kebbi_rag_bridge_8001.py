import csv
from datetime import datetime
import os
import paho.mqtt.client as mqtt
import requests
import sys
import time

# 強制支援 Windows 終端機 UTF-8 編碼
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except AttributeError:
        pass

# ==========================================
# 1. Adafruit IO (MQTT)、API 與 CSV 設定
# ==========================================
AIO_USERNAME = "HJL23"
AIO_KEY = os.environ.get("ADAFRUIT_IO_KEY", "").strip()

TOPIC_TO_API = f"{AIO_USERNAME}/feeds/to-api"      # 接收凱比問題的頻道
TOPIC_FROM_API = f"{AIO_USERNAME}/feeds/from-api"  # 傳送解答給凱比的頻道

# 同學新版 A0 Dense RAG API 的本機網址
RAG_API_URL = "http://127.0.0.1:8001/chat"

# CSV 紀錄檔路徑（預設儲存在與本程式相同的桌面資料夾）
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_LOG_PATH = os.path.join(BASE_DIR, "kebbi_rag_log_8001.csv")

def init_csv():
    """若 CSV 紀錄檔尚未建立，先建立檔案並寫入標題列 (UTF-8 BOM 避免 Excel 亂碼)"""
    if not os.path.isfile(CSV_LOG_PATH) or os.path.getsize(CSV_LOG_PATH) == 0:
        try:
            with open(CSV_LOG_PATH, mode="w", newline="", encoding="utf-8-sig") as f:
                writer = csv.writer(f)
                writer.writerow(["紀錄時間", "問題", "答案", "花費時間(秒)"])
        except Exception as e:
            print(f"⚠️ 初始化 CSV 紀錄檔失敗: {str(e)}")

def save_to_csv(timestamp, question, answer, elapsed_seconds):
    """將問題、答案與問到答花費時間追加寫入 CSV 紀錄檔"""
    file_exists = os.path.isfile(CSV_LOG_PATH) and os.path.getsize(CSV_LOG_PATH) > 0
    encoding = "utf-8" if file_exists else "utf-8-sig"
    mode = "a" if file_exists else "w"

    try:
        with open(CSV_LOG_PATH, mode=mode, newline="", encoding=encoding) as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["紀錄時間", "問題", "答案", "花費時間(秒)"])
            writer.writerow([timestamp, question, answer, f"{elapsed_seconds:.2f}"])
        print(f"💾 已紀錄至 CSV: {CSV_LOG_PATH}")
    except PermissionError:
        print(f"⚠️ CSV 寫入失敗：檔案可能正被 Excel 開啟中，請先關閉檔案 ({CSV_LOG_PATH})")
    except Exception as e:
        print(f"⚠️ CSV 寫入發生錯誤: {str(e)}")

# ==========================================
# 2. MQTT 事件回呼函式
# ==========================================
def on_connect(client, userdata, flags, rc):
    if rc == 0:
        print("🟢 已成功連線至 Adafruit IO MQTT 伺服器！")
        client.subscribe(TOPIC_TO_API)
        print(f"🎧 正在監聽凱比發問頻道: {TOPIC_TO_API}")
        print(f"🔗 目標 RAG API 網址: {RAG_API_URL}")
        print(f"📄 CSV 紀錄檔路徑: {CSV_LOG_PATH}\n" + "=" * 50)
    else:
        print(f"🔴 MQTT 連線失敗，錯誤碼: {rc}")

def on_message(client, userdata, msg):
    # 1. 收到凱比從 to-api 傳來的問題
    user_question = msg.payload.decode("utf-8").strip()
    if not user_question:
        return

    # 記錄提問時間並啟動計時器
    ask_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    start_time = time.perf_counter()

    print(f"\n🗣️ 收到凱比提問: {user_question}")

    # 2. 依照同學規定的格式打包 JSON
    api_payload = {
        "question": user_question
    }

    try:
        print("⏳ 正在傳送問題至 8001 Port RAG API...")
        # 發送 HTTP POST 請求給同學的 API (設定 timeout 避免無限卡死)
        response = requests.post(RAG_API_URL, json=api_payload, timeout=60)

        if response.status_code == 200:
            result = response.json()
            # 3. 取出回傳 JSON 裡面的 answer 欄位
            ai_answer = result.get("answer", "拍謝，學長剛剛沒聽清楚，可以再問一次嗎？")
        else:
            print(f"❌ API 回傳狀態碼異常 ({response.status_code}): {response.text}")
            ai_answer = "學長的大腦連線有點小狀況，請稍後再試喔！"

    except requests.exceptions.ConnectionError:
        print("❌ 無法連線至 127.0.0.1:8001，請確認同學的 RAG API 伺服器是否已啟動！")
        ai_answer = "目前連不上學長的大腦伺服器喔！"
    except Exception as e:
        print(f"❌ 呼叫 API 發生錯誤: {str(e)}")
        ai_answer = "系統處理問題時發生了一點小錯誤，請再問我一次！"

    # 4. 將純文字解答發布回 from-api 讓凱比唸出來
    client.publish(TOPIC_FROM_API, ai_answer)

    # 計算從收到問題到送出答案的總花費時間
    elapsed_time = time.perf_counter() - start_time

    # 5. 顯示問題、答案、問到答花費時間
    print("\n📋 【問答紀錄】")
    print(f"❓ 問題: {user_question}")
    print(f"🧠 答案: {ai_answer}")
    print(f"⏱️ 問到答花費時間: {elapsed_time:.2f} 秒")
    print(f"📤 已將回答發送至 {TOPIC_FROM_API}，等待凱比朗讀...")

    # 6. 輸出成 CSV 紀錄檔
    save_to_csv(ask_timestamp, user_question, ai_answer, elapsed_time)
    print("-" * 50)

# ==========================================
# 3. 啟動橋接器主程式
# ==========================================
if __name__ == "__main__":
    if not AIO_KEY:
        raise SystemExit("Set ADAFRUIT_IO_KEY in this terminal before starting the MQTT bridge.")
    init_csv()

    client = mqtt.Client()
    client.username_pw_set(AIO_USERNAME, AIO_KEY)

    client.on_connect = on_connect
    client.on_message = on_message

    print("🚀 正在啟動凱比與 A0 Dense RAG API 橋接程式...")
    client.connect("io.adafruit.com", 1883, 60)

    # 保持背景持續監聽
    client.loop_forever()

# 資科萬事通 Django：Windows HTTP IP 部署

本階段只提供 `http://伺服器IP:2330/`，使用既有 React＋Three.js 外觀與原語音、字幕、嘴型、手勢程式。Django 轉送文字問題至原 FastAPI，不載入模型，不啟動、停止或更動凱比服務。本階段不配置網域、子路徑、HTTPS或反向代理。

```text
其他電腦瀏覽器 → 遠端 Windows Waitress 0.0.0.0:2330
             → Django /api/chat → 原 FastAPI /chat
             → 原 FAQ／Cache／RAG／LLM → 原前端顯示與語音
```

## 啟動順序

1. 在遠端保留原本的 FastAPI／模型／凱比啟動方式，先確認 FastAPI 顯示 ready。
2. 另開遠端 PowerShell，設定網站專用環境變數並啟動 Django。FastAPI 與網站是不同程序、不同 Port。
3. 從另一台電腦開啟 `http://伺服器實際IP:2330/`。

## 第一次準備遠端網站環境

原部署說明使用 Windows；以下為 Windows PowerShell。請先切換至遠端專案的 `web\資科萬事通_遠端`，路徑依實際位置調整。同步原始碼、React建置檔、GLB及圖片，不複製本機虛擬環境、填有金鑰的檔案或ZIP備份。

預設 `python` 可能是3.8，不能用於 Django 5.2。建議使用 Python 3.13，為網站建立獨立環境，不要覆寫原模型環境：

```powershell
# 僅第一次、且 .venv-django 尚不存在時執行。
py -3.13 -m venv .venv-django
.\.venv-django\Scripts\python.exe -m pip install -r requirements-django.txt
```

網站依賴已包含原版 Azure SDK。先前只安裝Django套件的環境，請重新安裝更新後的清單；也可直接補裝原語音依賴：

```powershell
.\.venv-django\Scripts\python.exe -m pip install -r '02_語音服務/requirements-speech.txt'
```

Azure仍從遠端 `SPEECH_KEY`、`SPEECH_REGION`、`SPEECH_VOICE` 或原本的 `.env.speech` 讀取；不要將真實值寫入程式、提交Git或傳給開發工具。語音模組在網站程序內使用，不需要另外開語音Port。

`.env.speech` 必須位於 `web/資科萬事通_遠端/02_語音服務/.env.speech`，不是 `scu_site/` 或虛擬環境內。相同名稱的環境變數優先於檔案；預設Voice為 `zh-TW-YunJheNeural`。請保留原站使用的值，不要為了排錯任意換Voice。新 `.venv-django` 不會沿用舊 `.venv` 的已安裝套件。

## 展示前確認 Azure，而不是瀏覽器備援

啟動器新增無合成的 `speech_check`，會顯示目前Python路徑、SDK版本、設定來源與是否就緒，不輸出金鑰。未就緒時明確警告，但仍可啟動網站保留備援。

```powershell
# 只檢查本機套件與設定，不送Azure請求。
.\.venv-django\Scripts\python.exe -B manage.py speech_check --require-azure
Invoke-RestMethod 'http://127.0.0.1:2330/api/speech' | ConvertTo-Json -Depth 5
```

`configured=true` 只代表套件及設定可用，`synthesis_verified=false` 是刻意的，不能當成已驗證金鑰或已播放。`diagnostics.sdk_available`、`sdk_version`、`key_source`、`region_source`、`voice_source` 可協助辨識是否使用正確環境；不回傳金鑰或內容雜湊。

以下為**你在遠端手動執行**的真實合成測試，會使用一次Azure額度；不要把它當成無費用的健康檢查：

```powershell
.\.venv-django\Scripts\python.exe -B manage.py speech_check --synthesize --text '你好，我是資科萬事通。這是一段語音與嘴型同步測試。'
```

它只呼叫原版合成一次，驗證provider與Voice、完整24kHz／16-bit／單聲道WAV、字幕時間及非空viseme，成功才顯示 `synthesis_verified=true`，不印出音訊。沒有嘴型資料時不算通過。它不播放聲音；接著在網頁「人物動作預覽」按「檢查 Azure 設定」與「試聽 Azure 男聲」，確認音訊、字幕與嘴型。明確的Azure試聽不允許靠瀏覽器備援通過。

完成文字問答後，展開「耗時量測」可查看「本題語音」：Azure Speech或瀏覽器內建語音、Voice名稱、是否已開始播放。尚未播放時不宣稱已使用Azure。自動模式在Azure未配置時仍保留瀏覽器備援；Azure已選用但合成失敗時會報錯，不偷偷改用瀏覽器。

原語音核心保持不變：SSML語速 `-3%`，WAV為24kHz、16-bit單聲道；字幕bookmark及viseme事件的100ns時間轉為秒。前端仍以音訊currentTime同步字幕與嘴型，不另外用Django計時。安裝或變更環境後，Ctrl+C停止並重新執行 `啟動Django.cmd`，再以Ctrl+F5重新整理頁面。

## 每次啟動 Django

在網站根目錄的遠端 PowerShell 設定以下變數；`YOUR_SERVER_IP` 必須換成其他電腦實際連線使用的伺服器IP，不能原樣保留：

```powershell
$env:DJANGO_ALLOWED_HOSTS = 'YOUR_SERVER_IP,127.0.0.1,localhost'
$env:FASTAPI_BASE_URL = 'http://127.0.0.1:8001'

# 使用已安全保存在遠端的網站 SECRET_KEY；以下只供首次產生，值不會印出。
$env:DJANGO_SECRET_KEY = (& .\.venv-django\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(48))")

.\啟動Django.cmd
```

`8001`是原網站的範例，若原 FastAPI 使用其他Port，只修改 `FASTAPI_BASE_URL`，不要改模型服務的Port。若FastAPI不在同台，填入既有可連線的內部URL。正式使用時請安全保存同一個SECRET_KEY，避免每次重新產生；重啟更換key後需重新整理瀏覽器。

`啟動Django.cmd` 自動檢查必要環境變數，固定 `DEBUG=False`、HTTP根路徑、不信任代理Header，執行 `manage.py check` 與 `collectstatic` 後啟動：

```powershell
.\.venv-django\Scripts\waitress-serve.exe --listen=0.0.0.0:2330 --threads=8 scu_site.wsgi:application
```

使用單一Waitress程序與多個threads，不要用Django開發伺服器作為正式服務。保留視窗，Ctrl+C只停止網站，不停止模型或凱比。舊 `啟動網站.cmd`、`run.cmd`、`server.py` 仍屬舊HTTP Server，不是這個Django入口。

## 監聽位址與連線檢查

- `0.0.0.0:2330` 表示監聽遠端電腦所有IPv4介面，讓其他電腦可以連線；它不是要輸入瀏覽器的網址。
- 遠端本機可先開 `http://127.0.0.1:2330/`，其他電腦使用 `http://伺服器實際IP:2330/`。
- `DJANGO_ALLOWED_HOSTS` 只填主機名稱／IP，不含 `http://` 或 `:2330`，不使用 `*`；若使用多個網卡IP，填入所有需要的位址。
- Windows防火牆及網路設備必須允許需要的來源連至TCP2330。請由你或管理者確認；程式不建立規則、不停用防火牆，也不更動路由或遠端設定。
- 若需要只監聽指定網卡，可在啟動前設定 `$env:DJANGO_BIND_HOST = '伺服器該網卡IP'`；預設是 `0.0.0.0`。

遠端本機可執行唯讀健康檢查，不會產生模型回答：

```powershell
Invoke-RestMethod "$env:FASTAPI_BASE_URL/health"
Invoke-RestMethod 'http://127.0.0.1:2330/api/health'
```

其他電腦若無法連線，可先用 `Test-NetConnection 伺服器實際IP -Port 2330` 區分網路／監聽問題，再檢查網站視窗與ALLOWED_HOSTS。HTTP400通常需確認Host設定，503可能是模型忙碌或未就緒。

## 功能與限制

- `/`：Django Template載入原 React `app.js`、`app.css`，原GLB與圖片網址維持網域根路徑。
- `/api/chat`：原 `{ "message": "問題" }` 轉成 FastAPI `{ "question": "問題" }`；成功時回傳原 `answer` 與相容的 `stats`，不改寫答案。
- `/api/health`：檢查網站與 FastAPI；上游未就緒回503，但網站首頁仍可開啟。
- `/api/speech`、`/api/speech/warm`：保留原Azure WAV、字幕bookmark、viseme及連線池。
- 正式模式以WhiteNoise提供collectstatic後的JS、CSS、圖片、GLB；不將程式、金鑰或語音設定當靜態檔案公開。
- 問答只送一次，503、連線中斷、逾時及空回答保持錯誤，不當成答案、不自動重試。相同Request ID避免重送；結果不明時先確認模型是否仍忙碌。
- 同時只有原FastAPI允許的推論數量，不會因網站多threads而增加模型副本；網頁與機器人仍可能互相遇到busy，網站顯示忙碌而不修改模型規則。

**HTTP IP 的麥克風限制：** 原 `useSpeechRecognition.ts` 明確檢查 `window.isSecureContext`。其他電腦以一般HTTP IP開啟時，語音輸入會被既有規則阻擋；不能透過Django繞過。可先使用文字輸入，測試答案、Azure／瀏覽器語音播放、字幕、嘴型與手勢；遠端本機localhost可依瀏覽器支援測試麥克風。本階段不處理安全來源的部署。

前端等待上限維持60秒，Django上游預設55秒。原`.env.speech`與模型金鑰維持原方式，`.env.django.example`只作設定參考，不會自動載入。

## 本機開發與CPU測試

本機也使用獨立 `.venv-django`。開發時先設定 `DJANGO_DEBUG=1`、`FASTAPI_BASE_URL`，再執行：

```powershell
.\.venv-django\Scripts\python.exe -B manage.py runserver
```

預設Port為2330，只在本機監聽；可手動指定 `127.0.0.1:2330`。若要測真實遠端模型，FASTAPI_BASE_URL必須可從本機到達，且不因此改動既有模型監聽方式。

不需要模型、真實Azure金鑰或遠端服務的測試：

```powershell
$env:DJANGO_DEBUG = '1'
$env:FASTAPI_BASE_URL = 'http://mock.invalid:8001'
.\.venv-django\Scripts\python.exe -B manage.py test website -v 2
node --test website/test_bridge.mjs
```

Python測試使用Mock API／語音，包含HTTP IP、CSRF、錯誤處理、重複請求及 `DEBUG=False` 的collectstatic與GLB載入；Node測試只用內建工具。CPU通過不代表遠端麥克風、WebGL、實際模型回答與Azure合成已驗證。

## 檔案維護

網站入口為 `manage.py`、`scu_site/`、`website/` 與 `啟動Django.cmd`；原 `01_網站前端/`、`02_語音服務/`、角色與授權說明保留。此次已附上包含語音來源標示的 `web/app.js`，部署不需安裝Node或重新編譯，只需同步並collectstatic。

未來修改React原始碼才需使用原npm建置流程；原compiled CSS含內嵌背景素材，純JavaScript改動可先設 `$env:SCU_BUILD_JS_ONLY='1'` 再執行 `npm.cmd run build`，保留原已驗證CSS。更新網站後執行collectstatic並重啟網站。不要將 `.venv*`、`static_collected/`、真實`.env`、金鑰或ZIP備份加入Git。

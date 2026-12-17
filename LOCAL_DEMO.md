# 本機展示備援（Windows）

這是原有 V6 的本機啟動設定，不是另一套問答系統。

瀏覽器 → Django/Waitress `127.0.0.1:2330` → 原 FastAPI `127.0.0.1:8001`
→ 原 BGE-M3、138筆 FAQ、Semantic Cache、Type1/Type2 Dense RAG Top-5
→ NVIDIA `nvidia/nemotron-3.5-lightning-30b-a3b`。

**仍需要網際網路、NVIDIA API Key／模型權限與 Azure Speech。這不是完全離線版本。**
不載入本機 Llama 1B／3B，不更換雲端模型。保留原 Prompt、匹配門檻、TTL、LRU及生成參數。
CPU/fp32 是現有 A0 支援的本機檢索裝置設定；不代表 Lightning 的雲端精度改變。

## 1. FastAPI：第一個 PowerShell 視窗，在 Repository 根目錄

本機既有 Python 3.8 已有可用的 CPU 問答依賴。可先使用既有環境：

```powershell
$env:SCU_API_PYTHON = (Get-Command python.exe).Source
```

若需獨立安裝，建議另用 Python 3.11，勿修改遠端／GPU 的環境：

```powershell
py -3.11 -m venv .venv-local-api
.\.venv-local-api\Scripts\python.exe -m pip install -r baseline_api/requirements-local-cpu.txt
$env:SCU_API_PYTHON = "$PWD\.venv-local-api\Scripts\python.exe"
```

這份依賴表取自本機既有 CPU 套件版本；新環境的下載／安裝仍需自行執行驗證。Django 使用另一個環境，不要用 Python 3.8 安裝 Django 5.2。

已為這台電腦建立（Git 忽略的）`experiments/configs/local_demo_lightning.local.json`，
指定本機既有 Hugging Face snapshot，並完整驗證 BGE 身分一致。
若此檔遺失，可由範本複製，**只改 bge 為完整本機路徑**：

```powershell
# 僅在 .local.json 不存在時執行，不覆蓋已有設定
if (!(Test-Path experiments/configs/local_demo_lightning.local.json)) {
  Copy-Item experiments/configs/local_demo_lightning.json experiments/configs/local_demo_lightning.local.json
}
```

本機已驗證的模型路徑（不要選只有單一 safetensors 的不完整 snapshot）：
`%USERPROFILE%\.cache\huggingface\hub\models--BAAI--bge-m3\snapshots\5617a9f61b028005a4858fdac845db406aefb181`。
在 JSON 使用 `/` 或 `\\`。程式不展開 `%USERPROFILE%`，需填入實際完整路徑。
另一台電腦可複製完整的同版 BGE 目錄，或先從 BAAI/bge-m3 取得上述 revision 的完整 SentenceTransformer 資源；啟動不會自動下載，也不得改 hash 迴避驗證。
Dense Index 在 `experiments/vector_stores/type1_type2_bge_m3_v1`；不可用空檔取代或隨意重建。

### Python 3.8 的 Document pickle 相容副本

正式 `index.pkl` 是 Pydantic V2 的 Document 狀態；本機 LangChain 0.2.43 使用
Pydantic V1 相容層，直接讀取會產生 `KeyError: '__fields_set__'`。
不需升級套件或重新計算 BGE 向量。此電腦已產生
`experiments/vector_stores/type1_type2_bge_m3_v1_local_compat/`，並將本機 `.local.json`
的 `knowledge_index` 指向它。原始設定另保存為 `.before-index-compat.local.json`。

如需在同套依賴的其他電腦準備副本，執行：

```powershell
python -X utf8 -B -m baseline_api.local_index --config experiments/configs/local_demo_lightning.local.json
```

轉換工具只接受已知正式索引 SHA-256，以限制型 Reader 讀出 Document 純資料，
封鎖其他 pickle globals，再以當前環境建立 Document；不執行原 pickle 內類別的反序列化方法。
向量檔與 version.json 逐位元複製，4658份片段、內容、metadata、映射及檢索方式不變。
原始正式索引與 build receipt 不覆寫；副本另附 `local_compat_receipt.json`。
工具及啟動 preflight 均會用原 FAISSVectorStore.load 實際驗證副本、文件指紋與 Top-K 索引契約。
此離線載入檢查不載入 BGE 權重、不呼叫 NVIDIA，也不能取代正式服務的 `/health`。

安全輸入金鑰，不把實際值寫進命令歷史或檔案：

```powershell
$secret = Read-Host 'NVIDIA_API_KEY' -AsSecureString
$env:NVIDIA_API_KEY = [System.Net.NetworkCredential]::new('', $secret).Password
Remove-Variable secret
.\啟動本機FastAPI.cmd
```

此 launcher 先離線檢查模型 hash、FAQ、索引檔案、套件及金鑰是否設定，然後才啟動原 server。
離線檢查成功不代表權限／額度有效，也不代表模型已初始化。等待 `QA ready mode=integrated_cloud`。
另開 PowerShell：

```powershell
Invoke-RestMethod http://127.0.0.1:8001/health | Format-List
```

確認 ready、models_ready=true、provider=nvidia、model=Lightning、prompt=baseline_senior。
如啟動中或初始化失敗，先看 FastAPI 視窗錯誤，勿只看到 Port 開啟就當作可問答。
原 `/chat` 仍只接收 `{"question":"問題"}`，不需要 benchmark headers。

## 2. Django：第二個 PowerShell 視窗

```powershell
cd 'web\資科萬事通_遠端'
py -3.13 -m venv .venv-django
.\.venv-django\Scripts\python.exe -m pip install -r requirements-django.txt
$env:DJANGO_SECRET_KEY = & .\.venv-django\Scripts\python.exe -c 'import secrets; print(secrets.token_urlsafe(48))'
.\啟動本機Django.cmd
```

已有環境不必重建；套件含原 Azure Speech SDK。原設定檔放在
`web/資科萬事通_遠端/02_語音服務/.env.speech`，可參照同目錄 `.env.speech.example`；
`SPEECH_KEY`、`SPEECH_REGION`、`SPEECH_VOICE` 讀取方式不變，程序環境變數優先。
這個檔案不納入 Git。語音使用原 voice、WAV、時間軸、字幕／viseme／手勢流程。
本機 launcher 先執行 **不合成、不耗 Azure 額度** 的 `speech_check --require-azure`；
未設定／缺 SDK 時會明確停止，避免展示時誤以為瀏覽器備援就是 Azure。
此檢查無法證明 Azure 金鑰有效或實際合成成功。

launcher 固定本機 HTTP、DEBUG=False，設定 `FASTAPI_BASE_URL=http://127.0.0.1:8001`、
ALLOWED_HOSTS=localhost/127.0.0.1，collectstatic 後由 Waitress/WhiteNoise 提供原 React、JS/CSS、GLB 等。
不需 Node 重建前端，不處理網域、HTTPS或子路徑，不改原遠端 `啟動Django.cmd`。

開啟 **http://127.0.0.1:2330/**。可先檢查 `http://127.0.0.1:2330/api/health` 及
`http://127.0.0.1:2330/api/speech`。語音應 configured=true、sdk_available=true；實際播放時確認 Azure 引擎標記、聲音、字幕與嘴型。

## 本機實測與限制

- 第一次 FAQ 索引建立要將138題編碼，CPU啟動會較久；之後模型／索引在同一程序共用。
- 此機約16 GB RAM、Core Ultra 7 155H、Intel Graphics，未見NVIDIA CUDA裝置。BGE以CPU FP32執行，速度與遠端GPU不同，實際可用記憶體仍須觀察。
- 前端既有請求期限60秒，Django預設55秒；CPU／雲端過慢可能先逾時。這次未改原前端或生成參數；逾時可能已完成上游處理，不要立刻連續重送。
- 真實雲端問答、額度／權限、Azure合成及瀏覽器3D／嘴型效果需本人啟動後驗證；開發過程未啟動正式服務或呼叫雲端。
- FastAPI及Django各按Ctrl+C結束，Cache重啟清空。CSV仍追加到既有 `experiments/results/api_logs/v6_nvidia_chat_history.csv`，不覆寫歷史。
- 預設只監聽127.0.0.1，這階段不開凱比／區網。不更動防火牆。日後可明確設定 `SCU_API_HOST=0.0.0.0`，再由本人安排區網存取及安全設定。
- `.local.json`、模型、索引、虛擬環境及金鑰不加入Git。不要在執行期間修改被ResourceGuard保護的程式或資料。

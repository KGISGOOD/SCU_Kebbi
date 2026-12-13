# SCU_Kebbi Final Benchmark

七組實驗透過同一個 V6 HTTP Server，依序送出 `tests/questions/` 的 200 題，保留 A～F 分類與重複題。所有組別使用原始 FP32 BGE-M3、Type1／Type2 FAISS Dense Top-5 與 `baseline_senior`。結果集中在 Git 已忽略的 `tests/results/final_benchmark/`。

| 組別 | 路由 | 比較目的 | Server JSON（位於 `experiments/configs/final_benchmark/`） | CSV |
| --- | --- | --- | --- | --- |
| 01 | Dense RAG → 本機 3B Greedy | 本機生成基線 | `01_local_3b_greedy.json` | `01_local_3b_greedy.csv` |
| 02 | Dense RAG → 1B Draft／3B Target SD | 比較 SD 與 3B Greedy；Target 驗證 Draft，不另跑完整 Greedy | `02_local_speculative_decoding.json` | `02_local_speculative_decoding.csv` |
| 03 | Dense RAG → Lightning 或 Bolt | 比較兩個 NVIDIA 模型，依 Model ID 分組 | `03_cloud_lightning.json` 或 `04_bolt_rag_baseline.json` | `03_cloud_models_comparison.csv` |
| 04 | Dense RAG → Bolt | Bolt 消融比較基線 | `04_bolt_rag_baseline.json` | `04_bolt_rag_baseline.csv` |
| 05 | FAQ → Dense RAG → Bolt | 比較加入 FAQ 的效果 | `05_bolt_faq_rag.json` | `05_bolt_faq_rag.csv` |
| 06 | Cache → Dense RAG → Bolt | 比較加入 Semantic Cache 的效果 | `06_bolt_cache_rag.json` | `06_bolt_cache_rag.csv` |
| 07 | FAQ → Cache → Dense RAG → Bolt | 比較完整整合流程 | `07_bolt_final_integrated.json` | `07_bolt_final_integrated.csv` |

## GPU 環境

從專案根目錄操作，沿用支援 CUDA、FAISS、BGE-M3、Transformers speculative decoding 與 V6 API 的環境。所有組別皆需 `LOCAL_MODELS/bge-m3` 與已建置的 `experiments/vector_stores/type1_type2_bge_m3_v1`。01 另需 `LOCAL_MODELS/Llama-3.2-3B-Instruct`，02 再加 `LOCAL_MODELS/Llama-3.2-1B-Instruct`。05、07 會載入正式 FAQ 檔。

若 GPU 電腦的資源位置不同，可將對應 Server JSON 複製成 `*.local.json`，只改資源路徑。啟動 Server 時透過 `--config` 指定該檔，測試器也要用 `--server-config` 指定同一份。NVIDIA 金鑰只需設在啟動 Server 的 PowerShell：

```powershell
$env:NVIDIA_API_KEY = Read-Host 'NVIDIA API key'
```

Lightning 使用 `nvidia/nemotron-3.5-lightning-30b-a3b`，Bolt 使用 `nvidia/nemotron-3.5-bolt-e4b`。兩者均沿用 V6 的 `enable_thinking: false` 轉換。工作區既有正式 V6 Bolt 範本另有使用 `stg/` 的 gateway 設定。若實驗帳號的預設 gateway 拒絕指定的無前綴 ID，請在 Bolt 的 local 設定使用接受該 ID 的 NVIDIA HTTPS `/v1` 端點，並讓所有 Bolt 組別共用該端點。實際帳號權限及 ID 可用性需在正式執行時確認。Groq 的正式 V6 可照原有方式使用，本次第 03 組只有兩個 NVIDIA 模型。

## 啟動與測試

每次在 Server 視窗選一行啟動。切換不同設定前先結束舊 Server，等待新 Server 就緒後，在另一個 PowerShell 視窗執行對應測試器命令。

```powershell
$configs = 'experiments/configs/final_benchmark'
python -m baseline_api.server --config "$configs/01_local_3b_greedy.json"
python -m baseline_api.server --config "$configs/02_local_speculative_decoding.json"
python -m baseline_api.server --config "$configs/03_cloud_lightning.json"
python -m baseline_api.server --config "$configs/04_bolt_rag_baseline.json" # 03 Bolt 或 04
python -m baseline_api.server --config "$configs/05_bolt_faq_rag.json"
python -m baseline_api.server --config "$configs/06_bolt_cache_rag.json"
python -m baseline_api.server --config "$configs/07_bolt_final_integrated.json"
```

```powershell
$runner = 'tests/final_benchmark/run_benchmark.py'
python -X utf8 $runner --experiment 01
python -X utf8 $runner --experiment 02
python -X utf8 $runner --experiment 03 --model lightning
python -X utf8 $runner --experiment 03 --model bolt
python -X utf8 $runner --experiment 04
python -X utf8 $runner --experiment 05
python -X utf8 $runner --experiment 06
python -X utf8 $runner --experiment 07
```

測試器預設連 `http://127.0.0.1:8000`、HTTP timeout 180 秒、題間間隔 0 秒。可調整 `--base-url`、`--timeout`、`--interval`。測試器透過 `/health` 核對模型、解碼方式、功能開關、設定及資源身分，並透過同一 Server 的 `/chat` 逐題提交。Benchmark 設定啟動的 Server 使用 session／請求序號保護，正式 V6 互動客戶端應連回原正式設定的 Server。

### 正式測試前執行 Smoke Test

先用所選組別的 Server JSON 加上 `--benchmark-smoke` 啟動。以 07 為例，在 Server 視窗執行：

```powershell
python -m baseline_api.server --config experiments/configs/final_benchmark/07_bolt_final_integrated.json --benchmark-smoke
```

等 Server 就緒後，在另一個 PowerShell 視窗執行：

```powershell
python -X utf8 tests/final_benchmark/run_benchmark.py --experiment 07 --smoke-only
```

其他組別沿用上表對應的 Server JSON 和測試參數。第 03 組仍須指定 `--model lightning` 或 `--model bolt`，每個模型各用自己的 Smoke Server session。Smoke Test 依原始順序送出第 1、2 題，使用相同的 HTTP 與設定驗證流程。CSV 與 State 儲存在 `tests/results/final_benchmark/smoke/<server-session>/`。中斷後可在同一 Smoke Server 上，用原指令加 `--resume` 接續；結果不明的請求仍會阻止續跑。想重新跑兩題時，請重啟 Smoke Server，以取得新的 session 及輸出目錄。

**Smoke Test 後必須結束 Smoke Server，並移除 `--benchmark-smoke` 後重新啟動 Server，再執行正式 200 題。** Server 會拒絕用途不符的請求。正式測試會從新 session 與空 Cache 開始；Smoke 紀錄與正式結果各自保存。

### 第 03 組和第 04 組共用 Bolt

兩組的 Bolt 使用同一份 Server JSON，相同的 Bolt ID、生成設定、RAG、Prompt、200 題及功能開關。可先實測其中一組，再趁同一 Server 就緒時執行另一組的匯入命令。每次只選來源已有完整 200 筆的方向：

```powershell
python -X utf8 $runner --experiment 04 --reuse-bolt
python -X utf8 $runner --experiment 03 --model bolt --reuse-bolt
```

匯入先檢查來源完整性、模型、設定、RAG、Prompt、硬體／資源識別、題庫順序、程式識別、timeout 和 interval。條件一致才複用，這個操作只查 `/health`，不送問答。目標組會生成自己的 CSV 和 State，保留原量測時間及 `source_experiment`、`source_run_id`。匯入 03 Bolt 時會保留 03 Lightning 的資料列。共用結果在統計上是同一批量測。

### 中斷、續跑與 Cache

- 以原命令加 `--resume` 續跑。03 的 Lightning 和 Bolt 分別有自己的 State，可各自完成。每題先寫 State，再原子更新 CSV，啟動續跑時會依 State 重建輸出。
- 06 和 07 各自從剛啟動的 Server 及空 RAM Cache 開始。續跑必須使用原 Server session 且題目序號一致。清除、重啟或換 Server 會阻止含 Cache 的續跑。既有 Cache TTL 照常計時，長時間中斷可能使條目自然過期。
- Cache 關閉的組別可在相同資源與設定的新 Server 上續跑，新的 Server 要從零題開始。另一次獨立測量應使用乾淨的 Server，並先把既有 CSV 與對應 State 一起完整備份至輸出目錄以外。
- 明確拒絕的 HTTP 429、Server busy／未就緒、確定未連線等可限次重試。等待至少 5 秒，429 使用較長的 Retry-After 或重設時間。每日額度耗盡、400／401／403／404 或其他無法確認可安全重試的錯誤會停止。POST 逾時、連線重設或中斷後結果不明時，續跑會停止並保留待確認紀錄。

### CSV 欄位

各組採用相同 UTF-8 BOM 欄位。題號、分類、完整問題和答案、來源、模型 ID、Provider、FAQ／Cache 開關及解碼方式可用於分組。各階段耗時以秒計，總耗時採用 Server 整合推論計時，生成欄位為本機或雲端生成呼叫的外層計時，雲端另保留 API 往返耗時。未執行的階段、未提供的 tokens 或 finish reason 留空。失敗列記錄 HTTP 狀態、上游狀態、安全錯誤、重試次數，該題成功後 CSV 更新為成功列，先前失敗仍保留於 State。

重現欄位包含 UTC 測試時間、Prompt 版本與雜湊、設定／資源／題庫雜湊、測試端 Git HEAD、run ID、Server session 和 request ID。共用 Bolt 資料另帶原始組別和 run ID。

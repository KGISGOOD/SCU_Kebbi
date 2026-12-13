# SCU_Kebbi Final Benchmark

七組實驗使用 V6 HTTP Server、固定 200 題順序、原始 FP32 BGE-M3、Type1／Type2 FAISS Dense Top-5 與 `baseline_senior`。第 03 組保留既有 Lightning 結果，Bolt 暫停。第 04～07 組統一使用 Lightning。

| 組別 | 路由 | Server JSON（位於 `experiments/configs/final_benchmark/`） | CSV |
| --- | --- | --- | --- |
| 01 | Dense RAG → 本機 3B Greedy | `01_local_3b_greedy.json` | `01_local_3b_greedy.csv` |
| 02 | Dense RAG → 1B Draft／3B Target SD | `02_local_speculative_decoding.json` | `02_local_speculative_decoding.csv` |
| 03 | Dense RAG → Lightning，Bolt 暫停 | `03_cloud_lightning.json` | `03_cloud_models_comparison.csv` |
| 04 | Dense RAG → Lightning | `03_cloud_lightning.json` | `04_lightning_rag_baseline.csv` |
| 05 | FAQ → Dense RAG → Lightning | `05_lightning_faq_rag.json` | `05_lightning_faq_rag.csv` |
| 06 | Cache → Dense RAG → Lightning | `06_lightning_cache_rag.json` | `06_lightning_cache_rag.csv` |
| 07 | FAQ → Cache → Dense RAG → Lightning | `07_lightning_final_integrated.json` | `07_lightning_final_integrated.csv` |

Lightning 一律使用 `nvidia/nemotron-3.5-lightning-30b-a3b`、`https://integrate.api.nvidia.com/v1`、`enable_thinking: false`，其他生成參數也沿用第 03 組。第 03 與 04 組共用同一份 Server JSON，第 05～07 組的設定只切換 FAQ／Cache。02 的 Target 在 SD 過程驗證 Draft，省略額外的完整 Greedy 比對。

## GPU 環境

從專案根目錄操作，沿用支援 CUDA、FAISS、BGE-M3、Transformers speculative decoding 與 V6 API 的環境。各組需 `LOCAL_MODELS/bge-m3` 與已建置的 `experiments/vector_stores/type1_type2_bge_m3_v1`。01 需 `LOCAL_MODELS/Llama-3.2-3B-Instruct`，02 再加 `LOCAL_MODELS/Llama-3.2-1B-Instruct`。05、07 會載入正式 FAQ 檔。

GPU 電腦資源位置不同時，可將 Server JSON 複製為 `*.local.json`，只改資源路徑。Server 用 `--config`，測試器用 `--server-config` 指定同一份。NVIDIA 金鑰只需在 Server 視窗設定：

```powershell
$env:NVIDIA_API_KEY = Read-Host 'NVIDIA API key'
```

## 正式測試前執行 Smoke Test

在 Server 視窗選一行，等待就緒。換組時先結束上一個 Server。

```powershell
$configs = 'experiments/configs/final_benchmark'
python -m baseline_api.server --config "$configs/01_local_3b_greedy.json" --benchmark-smoke # 01
python -m baseline_api.server --config "$configs/02_local_speculative_decoding.json" --benchmark-smoke # 02
python -m baseline_api.server --config "$configs/03_cloud_lightning.json" --benchmark-smoke # 03
python -m baseline_api.server --config "$configs/03_cloud_lightning.json" --benchmark-smoke # 04
python -m baseline_api.server --config "$configs/05_lightning_faq_rag.json" --benchmark-smoke # 05
python -m baseline_api.server --config "$configs/06_lightning_cache_rag.json" --benchmark-smoke # 06
python -m baseline_api.server --config "$configs/07_lightning_final_integrated.json" --benchmark-smoke # 07
```

在另一個 PowerShell 視窗執行對應組別：

```powershell
$runner = 'tests/final_benchmark/run_benchmark.py'
python -X utf8 $runner --experiment 01 --smoke-only
python -X utf8 $runner --experiment 02 --smoke-only
python -X utf8 $runner --experiment 03 --model lightning --smoke-only
python -X utf8 $runner --experiment 04 --smoke-only
python -X utf8 $runner --experiment 05 --smoke-only
python -X utf8 $runner --experiment 06 --smoke-only
python -X utf8 $runner --experiment 07 --smoke-only
```

Smoke 只送原始第 1、2 題。01、02 輸出至 `tests/results/final_benchmark/smoke/<server-session>/`，03～07 的新 Smoke 結果使用其下的 `lightning_v2/`。在同一個 Smoke Server 可加 `--resume`；重新跑兩題須啟動新的 Smoke Server。

**Smoke 完成後，必須結束 Smoke Server，並用下列正式啟動指令重啟，讓正式測試使用獨立 Session 和空 Cache。**

## 正式 200 題

在 Server 視窗選一行：

```powershell
$configs = 'experiments/configs/final_benchmark'
python -m baseline_api.server --config "$configs/01_local_3b_greedy.json" # 01
python -m baseline_api.server --config "$configs/02_local_speculative_decoding.json" # 02
python -m baseline_api.server --config "$configs/03_cloud_lightning.json" # 03
python -m baseline_api.server --config "$configs/03_cloud_lightning.json" # 04
python -m baseline_api.server --config "$configs/05_lightning_faq_rag.json" # 05
python -m baseline_api.server --config "$configs/06_lightning_cache_rag.json" # 06
python -m baseline_api.server --config "$configs/07_lightning_final_integrated.json" # 07
```

在另一個視窗執行對應命令。第 03 組指令僅供需要新量測時使用，已完成的舊 Lightning 結果可保留供報告與驗證匯入。

```powershell
$runner = 'tests/final_benchmark/run_benchmark.py'
python -X utf8 $runner --experiment 01
python -X utf8 $runner --experiment 02
python -X utf8 $runner --experiment 03 --model lightning
python -X utf8 $runner --experiment 04
python -X utf8 $runner --experiment 05
python -X utf8 $runner --experiment 06
python -X utf8 $runner --experiment 07
```

預設連 `http://127.0.0.1:8000`，HTTP timeout 180 秒，題間間隔 0 秒。可用 `--base-url`、`--timeout`、`--interval` 調整。測試器先用 `/health` 核對 Session 用途、模型、解碼方式、功能開關、設定和資源，再用 `/chat` 依序送題。

### 第 04 組匯入第 03 組 Lightning 結果

啟動第 04 組正式 Server 後，可用下列指令代替第 04 組正式送題。這一步只讀 `/health`，不送問答。

```powershell
python -X utf8 tests/final_benchmark/run_benchmark.py --experiment 04 --reuse-lightning
```

測試器優先檢查 `lightning_v2/` 的第 03 組正式 CSV 與 State。該處兩者皆無時，才檢查原目錄的第 03 組。驗證需要原始 200 筆成功列、CSV 與 State 逐欄一致、相同模型／開關／設定／資源／Prompt／題庫／timeout／interval，以及相同程式識別，或已核對的遷移前版本 `a871643` 與其原始 runner 雜湊。驗證失敗時請移除 `--reuse-lightning`，重新執行第 04 組正式 200 題。05～07 各自執行正式 200 題。

### 結果版本與既有檔案

- 01、02 正式輸出沿用 `tests/results/final_benchmark/`。03～07 新的正式 CSV 與 State 放在 `tests/results/final_benchmark/lightning_v2/`。CSV 保留 `model_id`、`faq_enabled`、`cache_enabled` 與 `config_sha256` 供辨識。
- 舊第 03 組 CSV、State、04～07 Bolt CSV／State 與舊 Smoke 紀錄留在原位。舊 Bolt Server JSON 保留作歷史設定，04～07 的舊測試器設定移至 `configs/archive/bolt/`。目前測試器只選 Lightning，匯入檢查只取第 03 組的 Lightning 列。
- 舊 State 無法直接續跑到新雲端輸出目錄。01、02 的既有 State 仍受 runner 雜湊驗證，跨程式版本會拒絕續跑；既有完成資料可原樣保留。第 04 組的歷史相容只用於驗證後匯入完整的第 03 組 Lightning 正式紀錄。

### 中斷、續跑與 Cache

- 以原命令加 `--resume` 續跑。每題先寫 State，再原子更新 CSV。正式測試和 Smoke 各有自己的 State；Smoke 只能在原 Server Session 續跑。
- 06 和 07 各自從剛啟動的 Server 及空 RAM Cache 開始。續跑必須使用原 Server session 且題目序號一致。清除、重啟或換 Server 會阻止含 Cache 的續跑。既有 Cache TTL 照常計時，長時間中斷可能使條目自然過期。
- Cache 關閉的組別可在相同資源與設定的新 Server 上續跑，新的 Server 要從零題開始。另一次獨立測量應使用乾淨的 Server，並先把既有 CSV 與對應 State 一起完整備份至輸出目錄以外。
- 明確拒絕的 HTTP 429、Server busy／未就緒、確定未連線等可限次重試。等待至少 5 秒，429 使用較長的 Retry-After 或重設時間。每日額度耗盡、400／401／403／404 或其他無法確認可安全重試的錯誤會停止。POST 逾時、連線重設或中斷後結果不明時，續跑會停止並保留待確認紀錄。

### CSV 欄位

各組採用相同 UTF-8 BOM 欄位。題號、分類、完整問題和答案、來源、模型 ID、Provider、FAQ／Cache 開關及解碼方式可用於分組。各階段耗時以秒計，總耗時採用 Server 整合推論計時，生成欄位為本機或雲端生成呼叫的外層計時，雲端另保留 API 往返耗時。未執行的階段、未提供的 tokens 或 finish reason 留空。失敗列記錄 HTTP 狀態、上游狀態、安全錯誤、重試次數，該題成功後 CSV 更新為成功列，先前失敗仍保留於 State。

重現欄位包含 UTC 測試時間、Prompt 版本與雜湊、設定／資源／題庫雜湊、測試端 Git HEAD、run ID、Server session 和 request ID。04 匯入的資料另帶來源組別與原始 run ID，並保留原量測時間、Git HEAD 和設定雜湊。

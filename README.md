# 資科萬事通 V6

目前正式架構為 **FAQ → Semantic Cache → Type1／Type2 Dense RAG → Cloud API**。三個服務共用程式、BGE-M3、FAISS 及唯一正式 Prompt `baseline_senior`。FAQ／Cache 命中直接回答，雙層 Miss 才呼叫 Cloud API；Cloud 模式不載入本機 Llama Draft／Target。

| 正式服務 | Provider／Model ID | Port | 設定範本 |
|---|---|---|---|
| Groq GPT-OSS 20B | `groq`／`openai/gpt-oss-20b` | 8000 | `experiments/configs/integrated_baseline_v1.cloud.groq.gpt_oss_20b.json` |
| NVIDIA Lightning | `nvidia`／`nvidia/nemotron-3.5-lightning-30b-a3b` | 8001 | 由通用 `experiments/configs/integrated_baseline_v1.cloud.nvidia.json` 建立 local，再指定 Lightning |
| NVIDIA Bolt E4B | `nvidia`／`stg/nvidia/nemotron-3.5-bolt-e4b` | 8002 | `experiments/configs/integrated_baseline_v1.cloud.nvidia.bolt_e4b.json` |

Bolt 的直接 gateway 範本使用 `stg/`，程式不自動改寫 Model ID。Lightning／Bolt 的 `cloud.generation.enable_thinking: false` 轉成 HTTP Body 的 `chat_template_kwargs`。Groq GPT-OSS 的 `reasoning_effort` 不套用到 Nemotron。

## 目錄與依賴

```text
baseline_api/
  server.py                 # 共用 API、六項終端機資訊、追加歷史 CSV
  chat.py                   # 唯一 HTTP 互動入口
  integrated_chat.py        # 共用 FAQ → Cache → RAG runtime
  cloud.py                  # 共用 Groq／NVIDIA Adapter
  faq.py、faq_data.py        # FAQ 載入與安全接受
  cache.py、timing_output.py # Cache、資源驗證與計時
  speculative.py            # 本機研究比較支援
experiments/
  baselines/rag_baseline/    # RAG、prompts.py、build_index.py
  baselines/faq_semantic_matching/ # FAQMatcher
  algorithms/semantic_cache/ # RAM／FAISS Cache 核心
  algorithms/speculative_decoding/ # 保留研究比較與結果重現
  shared/                   # A0Adapter、Embedding、FAISS、檢索與索引驗證
  configs/                  # 範本；*.local.json 不進 Git
  datasets/                 # 正式138筆 FAQ
  vector_stores/、results/  # 本機索引及紀錄
tests/
  questions/                # 固定200題及預期資訊
  run_v6_questions.py        # HTTP 批次測試、即時儲存及續跑
  test_*.py                 # CPU／Mock 回歸測試
  results/                  # 真實結果與 State，必須保留
畢業專題_爬蟲/type1、type2/     # 原始知識，保留相對路徑
```

`server.py → IntegratedQA → FAQFallback／ReviewedCacheA0 → A0Adapter → RAGPipeline → CloudLLM` 是正式呼叫鏈。`shared/evaluation.py` 只保留 RAG／索引建置使用的 timer。`build_index.py`、來源解析與索引完整性工具須保留。

## 安裝與必要資料

優先沿用已驗證的 GPU 環境；新環境建議 Python 3.11，先依驅動安裝適合的 PyTorch，再安裝依賴：

```powershell
python -m pip install -r experiments/requirements.txt -r baseline_api/requirements.txt
python -m pip check
```

Cloud 仍需原始 BGE-M3（FP32、L2 正規化、512 tokens），維持設定中的 revision 與內容 Hash。新部署可另行下載；服務本身只載入本機模型：

```powershell
python -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-m3', revision='5617a9f61b028005a4858fdac845db406aefb181', local_dir='LOCAL_MODELS/bge-m3')"
```

已有可用 Dense Index 時直接沿用，不需重建。沒有時，從保留的 Type1／Type2 原始資料建立：

```powershell
python -m experiments.baselines.rag_baseline.build_index --offline --embedding-model-path LOCAL_MODELS/bge-m3 --device cuda --index-dir experiments/vector_stores/type1_type2_bge_m3_v1
```

加上 `--check-only` 可驗證現有索引。保留 `index.faiss`、`index.pkl`、版本及建置身分檔。建置會執行 Embedding，不是靜態檢查。

唯一 FAQ 為 `experiments/datasets/faq_精簡問答_138筆.csv`，只有「問題、答案」兩欄、共138筆，不依賴審核 CSV。API 啟動時讀取最新快照，與共用 BGE 建立一次記憶體 IndexFlatIP，不保存磁碟 FAQ 索引。更新 FAQ 後須重啟 API。

FAQ threshold 0.90、min_margin 0.05；Cache threshold 0.90、LRU容量128、寫入起算TTL3600秒、RAM、Experimental自動寫入，重啟清空。門檻尚未校準，自動快取標記 `unverified`，不等於已人工驗證。

## 本機設定與啟動

已有 GPU `.local.json` 時直接沿用，不覆寫路徑或生成參數。首次部署可從對應範本建立 local，以下以 Bolt 為例：

```powershell
$local = 'experiments/configs/integrated_baseline_v1.cloud.nvidia.bolt_e4b.local.json'
if (Test-Path $local) { throw '本機設定已存在，請檢查原檔，勿覆寫' }
Copy-Item experiments/configs/integrated_baseline_v1.cloud.nvidia.bolt_e4b.json $local
```

編輯 `bge`、`knowledge_index` 指向本機資源，`prompt_version` 維持 `baseline_senior`。Groq local 使用同名 `.gpt_oss_20b.local.json`。Lightning 使用 `integrated_baseline_v1.cloud.nvidia.local.json`；通用 NVIDIA 範本目前是 Llama 8B，**不是 Lightning 範本**。首次建立 Lightning local 時須明確指定表中的 Lightning `cloud.model`，並在 `cloud.generation` 加入 `"enable_thinking": false`；其他參數以實際已驗證的本機設定為準。

金鑰只在服務視窗的環境變數設定，不寫入 JSON、程式或 Git：

```powershell
$env:GROQ_API_KEY = Read-Host 'Groq API Key'
# NVIDIA 的服務視窗使用：
$env:NVIDIA_API_KEY = Read-Host 'NVIDIA API Key'
```

依需要在各自 PowerShell 視窗啟動，一個服務只使用一個 worker，不加 reload：

```powershell
python -m baseline_api.server --config experiments/configs/integrated_baseline_v1.cloud.groq.gpt_oss_20b.local.json --host 127.0.0.1 --port 8000
python -m baseline_api.server --config experiments/configs/integrated_baseline_v1.cloud.nvidia.local.json --host 127.0.0.1 --port 8001
python -m baseline_api.server --config experiments/configs/integrated_baseline_v1.cloud.nvidia.bolt_e4b.local.json --host 127.0.0.1 --port 8002
```

同時啟動三個服務時，各程序各自載入 BGE／索引與 RAM Cache，先確認 VRAM。互動工具只呼叫本機 API：

```powershell
python -X utf8 -m baseline_api.chat --url http://127.0.0.1:8000
python -X utf8 -m baseline_api.chat --url http://127.0.0.1:8001
python -X utf8 -m baseline_api.chat --url http://127.0.0.1:8002
```

輸入 `exit`、`quit`、`退出` 結束。每題單輪，沒有對話歷史。`GET /health` 載入中503、ready後200，顯示 Provider／Model／Prompt及金鑰是否設定，不顯示金鑰。`POST /chat` 接收 `{"question":"問題"}`。忙碌時拒絕併發推論；逾時後不要直接重送。

## 紀錄與200題測試

| 服務 | API 歷史 CSV | 批次 CSV／State 前綴 |
|---|---|---|
| Groq | `experiments/results/api_logs/v6_cloud_chat_history.csv` | `tests/results/v6_groq_test_results` |
| Lightning | `experiments/results/api_logs/v6_nvidia_chat_history.csv` | `tests/results/v6_nvidia_test_results` |
| Bolt | `experiments/results/api_logs/v6_nvidia_bolt_chat_history.csv` | `tests/results/v6_nvidia_bolt_test_results` |

結果為 `.csv`、續跑檔為 `.state.json`。成功回答追加 UTF-8 BOM CSV，不因重啟清空；CSV writer 處理逗號、引號及換行。Cloud 耗時含網路與雲端推論，不能當成純模型生成時間，SD／Greedy留空。終端機保留問題、答案、來源、階段耗時、總耗時、Output Tokens。可選 `--run-dir experiments/results/<全新目錄>` 保存設定、身分與 JSONL，既有目錄不覆寫。

API ready 後選擇相同模型、設定與 Port；以下會實際消耗雲端額度：

```powershell
python -X utf8 tests/run_v6_questions.py --groq --base-url http://127.0.0.1:8000 --timeout 180
python -X utf8 tests/run_v6_questions.py --nvidia --nvidia-config experiments/configs/integrated_baseline_v1.cloud.nvidia.local.json --base-url http://127.0.0.1:8001 --timeout 180
python -X utf8 tests/run_v6_questions.py --nvidia-bolt --nvidia-config experiments/configs/integrated_baseline_v1.cloud.nvidia.bolt_e4b.local.json --base-url http://127.0.0.1:8002 --timeout 180
```

固定 A35、B35、C35、D35、E30、F30，共200題，保留順序與重複題。每題成功後立即 flush／fsync CSV、更新 State。Cloud 再次執行會自動續跑，也可加 `--resume`。結果不明的 Timeout 安全停止，人工確認歷史後才可用 `--resume --retry-uncertain`。測試時不要另送互動問題、重啟 API 或清空 Cache。

正常題間隔 Groq10秒、Lightning20秒、Bolt0秒，可用 `--interval` 調整。Bolt 安全重試等待5秒；429遵守上游較長恢復時間。Groq／Lightning維持原策略。重試有上限，明確4xx、每日額度耗盡或不確定請求停止並保留進度。Bolt以完整 JSON 設定 SHA-256核對 Server；Groq／Lightning沿用 Provider／Model檢查。

## 維護與驗證界線

```powershell
python -B -X utf8 -m unittest discover -s tests -p 'test_*.py' -q
git diff --check
```

CPU 測試使用替身與暫存目錄，不呼叫真實 Cloud API。既有 Prompt 測試包含全文雜湊與政策文字斷言；正式 Prompt 另行修改後，這些測試可能失敗，不能自動修改 Prompt 或放寬斷言。Prompt 文字不保證模型回答品質；程式不另行截斷答案。

本機 SD＋Greedy、SD Only、3B Only 設定與回歸測試保留供研究比較／舊結果重現，不是上述三個正式 Cloud 服務。GLM／Mistral專用範本與旗標已移除。模型、索引、`.local.json`、金鑰與歷史結果不應加入 Git；忽略規則不等於備份，不要用 `git clean` 清除本機研究資料。

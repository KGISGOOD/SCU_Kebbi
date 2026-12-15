"""Resolve experiment manifests and pin the Server settings that affect comparison."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = Path(__file__).resolve().parent / 'configs'
SERVER_CONFIGS = ROOT / 'experiments/configs/final_benchmark'
EXPERIMENTS = tuple(f'{number:02}' for number in range(1, 8))
GEMINI_EXPERIMENT = 'gemini_rag_baseline'
LIGHTNING_EXPERIMENTS = EXPERIMENTS[2:]
LIGHTNING_VERSION = 'lightning_v2'
LIGHTNING_SWITCHES = {
    '03': (False, False), '04': (False, False), '05': (True, False),
    '06': (False, True), '07': (True, True),
}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def experiment(number, model_alias, override):
    if number == GEMINI_EXPERIMENT:
        manifest_path = CONFIGS / f'{GEMINI_EXPERIMENT}.json'
    else:
        manifest_path, = CONFIGS.glob(f'{number}_*.json')
    manifest = read_json(manifest_path)
    models = manifest['models']
    if model_alias is None and len(models) == 1:
        model_alias = next(iter(models))
    if model_alias not in models:
        raise ValueError(f'{number} 的 --model 必須是 {", ".join(models)}')
    model = models[model_alias]
    template = read_json(SERVER_CONFIGS / (model['server'] + '.json'))
    if number == GEMINI_EXPERIMENT:
        from baseline_api.gemini import MODEL, validate_gemini
        baseline = read_json(SERVER_CONFIGS / '03_cloud_lightning.json')
        validate_gemini(template)
        if (template != dict(baseline, cloud=template['cloud'])
                or (model['provider'], model['model'], model['decoding']) != ('gemini', MODEL, 'Cloud')):
            raise ValueError('Gemini 必須沿用 Lightning 的 RAG 基準與輸出上限。')
    if number in LIGHTNING_EXPERIMENTS:
        baseline = read_json(SERVER_CONFIGS / '03_cloud_lightning.json')
        faq, cache = LIGHTNING_SWITCHES[number]
        expected = dict(baseline, benchmark={'faq_enabled': faq, 'cache_enabled': cache})
        if (template != expected or model['provider'] != baseline['cloud']['provider']
                or model['model'] != baseline['cloud']['model'] or model['decoding'] != 'Cloud'):
            raise ValueError('Lightning 實驗設定必須與 03 基準一致，只能切換 FAQ／Cache。')
    config = read_json(override) if override is not None else template
    # Keep experimental variables fixed. Allow GPU-local paths to the same resources.
    normalized = dict(config)
    for key in ('bge', 'knowledge_index', 'model'):
        if key in config and key in template and isinstance(config[key], str) and config[key].strip():
            normalized[key] = template[key]
    if template.get('speculative', {}).get('draft_model') and isinstance(config.get('speculative'), dict):
        draft = config['speculative'].get('draft_model')
        if isinstance(draft, str) and draft.strip():
            normalized['speculative'] = dict(config['speculative'], draft_model=template['speculative']['draft_model'])
    if normalized != template:
        raise ValueError('Server 設定與實驗範本不一致。只允許調整資源位置。')
    return manifest, model_alias, model, config

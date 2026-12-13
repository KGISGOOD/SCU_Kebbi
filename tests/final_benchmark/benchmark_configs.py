"""Resolve experiment manifests and pin the Server settings that affect comparison."""
import json
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = Path(__file__).resolve().parent / 'configs'
SERVER_CONFIGS = ROOT / 'experiments/configs/final_benchmark'
EXPERIMENTS = tuple(f'{number:02}' for number in range(1, 8))


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def experiment(number, model_alias, override):
    manifest_path, = CONFIGS.glob(f'{number}_*.json')
    manifest = read_json(manifest_path)
    models = manifest['models']
    if model_alias is None and len(models) == 1:
        model_alias = next(iter(models))
    if model_alias not in models:
        raise ValueError(f'{number} 的 --model 必須是 {", ".join(models)}')
    model = models[model_alias]
    template = read_json(SERVER_CONFIGS / (model['server'] + '.json'))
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
    # All Bolt groups must use the same endpoint and unprefixed model ID.
    if model_alias == 'bolt' and isinstance(config.get('cloud'), dict):
        endpoint = config['cloud'].get('base_url')
        if isinstance(endpoint, str):
            url = urlsplit(endpoint)
            if (url.scheme == 'https' and url.hostname and not (url.username or url.password or url.query or url.fragment)
                    and url.path.rstrip('/').endswith('/v1')):
                normalized['cloud'] = dict(config['cloud'], base_url=template['cloud']['base_url'])
    if normalized != template:
        raise ValueError('Server 設定與實驗範本不一致。只允許調整資源位置或 Bolt HTTPS endpoint。')
    return manifest, model_alias, model, config

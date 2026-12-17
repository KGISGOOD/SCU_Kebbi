"""Offline local-demo preflight; never loads model weights or calls a provider."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path

from baseline_api.cloud import PROVIDERS
from baseline_api.faq_data import load_csv_candidates
from baseline_api.server import ROOT, load_settings
from experiments.shared.model_resources import inference_identity


def check_index(index):
    from baseline_api.local_index import verify_copy
    if not (index / 'local_compat_receipt.json').is_file():
        raise ValueError('Use the verified local compatible index: python -m baseline_api.local_index --config <your .local.json>')
    return verify_copy(index)


def check(config_path, root=ROOT):
    config = load_settings(config_path)
    if 'cloud' not in config or 'benchmark' in config:
        raise ValueError('Local website needs a Cloud integrated config WITHOUT benchmark headers.')
    if config['device'] != 'cpu' or config['precision'] != 'fp32':
        raise ValueError('This local Intel/CPU demo explicitly requires cpu + fp32; no silent fallback.')

    def resource(value):
        path = Path(value).expanduser()
        return path if path.is_absolute() else Path(root) / path

    bge = resource(config['bge'])
    identity = inference_identity(bge, sentence_model=True)
    if identity['content_sha256'] != config['faq']['bge_content_sha256']:
        raise ValueError('BGE identity differs from the pinned original model; do not replace the hash.')
    index = resource(config['knowledge_index'])
    for name in ('index.faiss', 'index.pkl'):
        if not (index / name).is_file() or (index / name).stat().st_size == 0:
            raise ValueError('Missing existing Dense Index: ' + str(index / name))
    store = check_index(index)
    rows, _ = load_csv_candidates(resource(config['faq']['faq_file']))
    # Check installed distributions, without importing torch or constructing a model.
    packages = {name: importlib.metadata.version(name) for name in (
        'fastapi', 'uvicorn', 'torch', 'transformers', 'sentence-transformers',
        'faiss-cpu', 'numpy', 'langchain-core')}
    env_name = PROVIDERS[config['cloud']['provider']]
    return dict(preflight_only=True, models_loaded=False, provider=config['cloud']['provider'],
                model=config['cloud']['model'], device=config['device'], precision=config['precision'],
                bge_path=str(bge), bge_identity_verified=True, faq_count=len(rows),
                dense_index_files_present=True, dense_index_load_verified=True,
                dense_chunk_count=store.index.ntotal, prompt_version=config['prompt_version'],
                key_environment=env_name, key_configured=bool(os.environ.get(env_name, '').strip()),
                packages=packages)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    try:
        result = check(args.config)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if not result['key_configured']:
            print('NOT READY: set ' + result['key_environment'] + ' in the launching terminal. Key not displayed.')
            return 1
        print('Offline preflight passed. Only the running API /health can confirm actual initialization.')
        return 0
    except (OSError, ValueError, importlib.metadata.PackageNotFoundError) as exc:
        print('Local preflight failed: ' + str(exc))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())

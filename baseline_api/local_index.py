"""Convert only the known project docstore serialization; never embed or rebuild vectors."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import pickle
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'experiments/vector_stores/type1_type2_bge_m3_v1'
TARGET = SOURCE.with_name(SOURCE.name + '_local_compat')
# Identity of the existing formal project index, confirmed against its build receipt.
ORIGINAL_HASHES = {
    'index.faiss': 'cbc03a54befce8553cc1d0dc69c59aa119b0f179b260ed6b60b6d743fe0eac47',
    'index.pkl': '7be3e312988339ca940032651c48b4972eb714e87ec96d18b0be6c6353cf69b4',
    'version.json': '6eb30d8c25983a34c1835e8a8643e2f295abb8e3120f761b1be1b9b796d3c8a0',
}


class _Record:
    def __setstate__(self, state):
        self.state = state


class _Reader(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ('langchain_core.documents.base', 'Document'):
            return _Record  # Never invoke LangChain/Pydantic deserialization hooks.
        raise pickle.UnpicklingError('Blocked pickle global: ' + module + '.' + name)

    def persistent_load(self, pid):
        raise pickle.UnpicklingError('Persistent pickle references are forbidden')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def records(raw):
    stream = io.BytesIO(raw)
    data = _Reader(stream).load()
    if stream.read() or not isinstance(data, dict) or set(data) != {'docstore', 'index_to_docstore_id'}:
        raise ValueError('Invalid project docstore envelope')
    if not isinstance(data['docstore'], list) or not data['docstore']:
        raise ValueError('Empty/invalid document list')
    fields = []
    for doc in data['docstore']:
        if type(doc) is not _Record or not isinstance(doc.state, dict):
            raise ValueError('Unexpected document record')
        field = doc.state.get('__dict__')
        if (not isinstance(field, dict) or set(field) - {'id', 'type', 'page_content', 'metadata'}
                or field.get('type') != 'Document' or not isinstance(field.get('page_content'), str)
                or not field['page_content'].strip() or not isinstance(field.get('metadata'), dict)
                or doc.state.get('__pydantic_extra__') or doc.state.get('__pydantic_private__')):
            raise ValueError('Unexpected document fields; refusing lossy conversion')
        # Only JSON-compatible metadata; no arbitrary serialized objects are permitted.
        json.dumps(field, ensure_ascii=False, allow_nan=False)
        fields.append(field)
    mapping = data['index_to_docstore_id']
    if (not isinstance(mapping, dict) or set(mapping) != set(range(len(fields)))
            or any(type(k) is not int or type(v) is not int for k, v in mapping.items())
            or set(mapping.values()) != set(range(len(fields)))):
        raise ValueError('Incomplete document/vector mapping')
    return fields, mapping


def verify_copy(path):
    path = Path(path)
    manifest = json.loads((path / 'local_compat_receipt.json').read_text(encoding='utf-8'))
    if manifest['original_hashes'] != ORIGINAL_HASHES:
        raise ValueError('Unknown original index identity')
    for name in ORIGINAL_HASHES:
        if sha(path / name) != manifest['local_hashes'][name]:
            raise ValueError('Local index integrity mismatch: ' + name)
    if (manifest['local_hashes']['index.faiss'] != ORIGINAL_HASHES['index.faiss']
            or manifest['local_hashes']['version.json'] != ORIGINAL_HASHES['version.json']):
        raise ValueError('Vectors or retrieval version changed')
    records((path / 'index.pkl').read_bytes())  # Restricted audit before the native loader.
    from experiments.shared.vector_store import FAISSVectorStore
    from experiments.shared.index_validation import validate_loaded_store
    version = json.loads((path / 'version.json').read_text(encoding='utf-8'))
    store = FAISSVectorStore(version['embedding_dimension'], str(path))
    if not store.load():
        raise ValueError('Local Document serialization is incompatible with this Python; recreate in a new folder')
    validate_loaded_store(store, version['embedding_dimension'], version)
    return store


def convert(source=SOURCE, target=TARGET):
    source, target = Path(source).resolve(), Path(target).resolve()
    if source == target:
        raise ValueError('Never overwrite the formal index')
    for name, expected in ORIGINAL_HASHES.items():
        if sha(source / name) != expected:
            raise ValueError('Formal index differs from the known build receipt: ' + name)
    fields, mapping = records((source / 'index.pkl').read_bytes())
    if target.exists():
        store = verify_copy(target)
    else:
        from langchain_core.documents import Document
        documents = [Document(**field) for field in fields]
        for field, doc in zip(fields, documents):
            if any(getattr(doc, key) != value for key, value in field.items()):
                raise ValueError('Document content/metadata changed during conversion')
        target.mkdir(parents=True, exist_ok=False)
        for name in ('index.faiss', 'version.json', 'dense_build_receipt.json'):
            shutil.copyfile(source / name, target / name)
        with (target / 'index.pkl').open('xb') as stream:
            pickle.dump({'docstore': documents, 'index_to_docstore_id': mapping}, stream)
        manifest = dict(original_hashes=ORIGINAL_HASHES,
                        local_hashes={name: sha(target / name) for name in ORIGINAL_HASHES},
                        python=sys.version, conversion='Document serialization only; vectors copied byte-for-byte')
        (target / 'local_compat_receipt.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
        store = verify_copy(target)
    if len(store.docstore) != len(fields) or store.index_to_docstore_id != mapping:
        raise ValueError('Converted document mapping differs')
    for field, doc in zip(fields, store.docstore):
        if any(getattr(doc, key) != value for key, value in field.items()):
            raise ValueError('Converted document content differs')
    return store


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, help='Only an ignored *.local.json will be updated')
    args = parser.parse_args()
    path = Path(args.config).resolve()
    if not path.name.endswith('.local.json'):
        raise ValueError('Refusing to change a shared/remote config template')
    config = json.loads(path.read_text(encoding='utf-8-sig'))
    if config.get('cloud', {}).get('model') != 'nvidia/nemotron-3.5-lightning-30b-a3b' or 'benchmark' in config:
        raise ValueError('Expected final integrated Lightning config, without benchmark')
    store = convert()
    config['knowledge_index'] = TARGET.relative_to(ROOT).as_posix()
    backup = path.with_name(path.stem + '.before-index-compat.local.json')
    if not backup.exists():
        shutil.copyfile(path, backup)
    path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('Verified local index:', TARGET)
    print('Documents:', len(store.docstore), 'Dimension:', store.index.d, 'Vectors:', store.index.ntotal)
    print('Original vectors, content, metadata and mapping preserved; no embedding/model/API call.')


if __name__ == '__main__':
    main()

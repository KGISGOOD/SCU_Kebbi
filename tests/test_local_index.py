"""Offline real-index compatibility tests; never constructs BGE or a Cloud client."""
import io
import json
import pickle
from pathlib import Path
import tempfile
import unittest

from baseline_api import local_index


class LocalIndexTests(unittest.TestCase):
    def test_formal_v2_state_explains_old_document_failure_without_executing_pickle_classes(self):
        raw = (local_index.SOURCE / 'index.pkl').read_bytes()
        self.assertEqual(local_index.sha(local_index.SOURCE / 'index.pkl'), local_index.ORIGINAL_HASHES['index.pkl'])
        data = local_index._Reader(io.BytesIO(raw)).load()
        state = data['docstore'][0].state
        self.assertIn('__pydantic_fields_set__', state)
        self.assertNotIn('__fields_set__', state)
        from langchain_core.documents import Document
        if '__fields_set__' in Document.__setstate__.__code__.co_consts:
            with self.assertRaisesRegex(KeyError, '__fields_set__'):
                Document.__setstate__(Document.__new__(Document), state)

    def test_unexpected_pickle_global_is_blocked(self):
        with self.assertRaisesRegex(pickle.UnpicklingError, 'Blocked pickle global'):
            local_index.records(pickle.dumps(eval))

    def test_trailing_pickle_data_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'envelope'):
            local_index.records(pickle.dumps({'docstore': [], 'index_to_docstore_id': {}}) + b'garbage')

    def test_unknown_original_hash_is_refused_before_unpickling(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'source'
            source.mkdir()
            (source / 'index.faiss').write_bytes(b'not-the-formal-index')
            with self.assertRaisesRegex(ValueError, 'known build receipt'):
                local_index.convert(source, Path(directory) / 'target')

    def test_real_index_roundtrip_preserves_all_documents_vectors_mapping_and_top5(self):
        import numpy as np
        before = {name: local_index.sha(local_index.SOURCE / name) for name in local_index.ORIGINAL_HASHES}
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / 'compatible'
            store = local_index.convert(target=target)
            self.assertEqual(len(store.docstore), 4658)
            self.assertEqual(store.index.d, 1024)
            self.assertEqual(store.index.ntotal, 4658)
            self.assertEqual(local_index.sha(target / 'index.faiss'), before['index.faiss'])
            self.assertEqual(local_index.sha(target / 'version.json'), before['version.json'])
            vector = np.asarray(store.index.reconstruct(0), dtype=np.float32)
            docs, scores = store.similarity_search(vector, k=5)
            self.assertEqual(len(docs), 5)
            self.assertGreater(scores[0], 0.99)
            self.assertEqual(store.docstore[0].page_content, docs[0].page_content)
            local_index.convert(target=target)  # Re-run verifies the existing copy rather than overwriting it.
            (target / 'index.pkl').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'integrity mismatch'):
                local_index.verify_copy(target)
        self.assertEqual(before, {name: local_index.sha(local_index.SOURCE / name)
                                  for name in local_index.ORIGINAL_HASHES})


if __name__ == '__main__':
    unittest.main()

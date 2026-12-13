"""FAQ -> reviewed/experimental cache -> existing A0; V6 shared routing runtime."""
import json
from pathlib import Path
import time

from .faq import FAQFallback, validate_faq_config
from .cache import ReviewedCacheA0, ResourceGuard, validate_options
from experiments.shared.a0_adapter import measured, file_hash

ROOT = Path(__file__).resolve().parents[1]


def load_config(path):
    path = Path(path).expanduser()
    path = path if path.is_absolute() else ROOT / path
    config = json.loads(path.read_text(encoding='utf-8-sig'))
    if 'benchmark' in config:
        switches = config['benchmark']
        if (not isinstance(switches, dict) or set(switches) != {'faq_enabled', 'cache_enabled'}
                or any(type(value) is not bool for value in switches.values())):
            raise ValueError('benchmark requires boolean faq_enabled and cache_enabled switches')
    validate_faq_config(config.get('faq'))
    validate_options(config.get('cache'))
    from experiments.baselines.rag_baseline.prompts import validate_prompt_version
    validate_prompt_version(config.get('prompt_version'))
    if (config['faq'].get('acceptance_mode') != 'experimental'
            or config['faq']['threshold'] != 0.9 or config['faq'].get('min_margin') != 0.05
            or config['cache'].get('acceptance_mode') != 'experimental'
            or not config['cache'].get('auto_write') or config['cache']['threshold'] != 0.9):
        raise ValueError('integrated candidate requires baseline_senior, experimental FAQ/cache, 0.9 thresholds and FAQ margin 0.05')
    if 'cloud' in config:
        from .cloud import validate_cloud
        validate_cloud(config)
    else:
        from .speculative import validate_speculative
        validate_speculative(config)
    return config


class IntegratedQA:
    def __init__(self, root, config):
        if 'cloud' in config:
            from .cloud import create_cloud_adapter
            self.adapter = create_cloud_adapter(root, config)
        else:
            from .speculative import SpeculativeA0
            self.adapter = SpeculativeA0(root, config)
        switches = config.get('benchmark', {'faq_enabled': True, 'cache_enabled': True})
        self.faq = FAQFallback(root, config, self.adapter) if switches['faq_enabled'] else None
        faq_identity = self.faq.identity['faq'] if self.faq is not None else None
        hashes = dict(faq_identity['input_sha256']) if faq_identity is not None else {}
        # Pin routing code and FAQ resources as well as the existing A0 resources.
        hashes.update({str(p.resolve()): file_hash(p) for p in Path(__file__).parent.glob('*.py')})
        self.guard = ResourceGuard(self.adapter, extra_hashes=hashes)
        try:
            self.cache = (ReviewedCacheA0(self.adapter, config['cache'], resource_guard=self.guard)
                          if switches['cache_enabled'] else None)
        except Exception:
            self.guard.close()
            raise
        self.identity = {'a0': self.adapter.identity, 'faq': faq_identity,
                         'cache': self.cache.identity if self.cache is not None else None, 'extra_sha256': hashes,
                         'formal_quality_certified': False}

    def answer(self, question):
        start = time.perf_counter()
        _, validation = measured(self.guard.verify)
        vector, embedding = measured(self.adapter.embed, question)
        answer, faq, faq_seconds = None, {}, None
        if self.faq is not None:
            (answer, faq), faq_seconds = measured(self.faq.match_only, question, query_vector=vector)
        timing = {'resource_validation_seconds': validation, 'embedding_seconds': embedding,
                  'faq_seconds': faq_seconds, 'cache_lookup_seconds': 0.,
                  'rag_llm_seconds': 0., 'cache_write_seconds': 0.}
        cache_detail = None
        rag_detail = None
        layers = ['faq'] if self.faq is not None else []
        if faq.get('faq_accepted'):
            source, verification = 'faq', 'unverified'
        elif self.cache is not None:
            layers.append('cache')
            answer, cache_detail = self.cache.answer(question, query_vector=vector)
            source, verification = cache_detail['answer_source'], cache_detail['answer_verification']
            rag_detail = cache_detail.get('rag_detail')
            for name, value in cache_detail['timings'].items():
                timing[name] = timing.get(name, 0.) + value
        else:
            (answer, rag_detail), timing['rag_llm_seconds'] = measured(
                self.adapter.answer, question, query_vector=vector)
            source, verification = 'rag', 'unverified'
        if source == 'rag':
            layers.extend(('rag', 'llm'))
        speculative = {}
        if 'cloud' in self.adapter.config:
            speculative['cloud'] = {'provider': self.adapter.config['cloud']['provider'],
                                    'model': self.adapter.config['cloud']['model'], 'request_seconds': None,
                                    'output_token_count': None}
            if source == 'rag':
                speculative['cloud'].update(rag_detail['cloud'])
            timing['cloud_request_seconds'] = speculative['cloud']['request_seconds']
        if 'speculative' in self.adapter.config:
            from .speculative import unused_statistics
            speculative['speculative'] = (rag_detail.get('speculative')
                                          if source == 'rag' else unused_statistics())
        return answer, {**speculative, 'answer_source': source, 'answer_verification': verification,
                        'layers': layers, 'faq': faq, 'cache': cache_detail, 'rag_detail': rag_detail,
                        'cache_size': len(self.cache.cache.entries) if self.cache is not None else None,
                        'timings': timing, 'total_seconds': time.perf_counter()-start}

    def close(self):
        self.guard.close()
        if hasattr(self.adapter, 'close'):
            self.adapter.close()

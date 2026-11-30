"""Opt-in A0 generation adapter; reuse the existing Target-verified SD engine."""
from copy import deepcopy
from pathlib import Path
import time
import uuid

from experiments.shared.a0_adapter import A0Adapter, measured, file_hash
from experiments.shared.identity import fingerprint
from experiments.algorithms.speculative_decoding.engine import SDEngine


def validate_speculative(config):
    options = config.get('speculative')
    if not isinstance(options, dict) or set(options) - {'mode'} != {'enabled', 'draft_model', 'draft_tokens', 'verify_greedy'}:
        raise ValueError('invalid speculative configuration')
    mode = options.get('mode', 'verified')
    if mode not in ('verified', 'sd_only', '3b_only') or options['enabled'] is not (mode != '3b_only'):
        raise ValueError('mode must be verified/sd_only with SD enabled, or explicit 3b_only with SD disabled')
    if options['verify_greedy'] is not (mode == 'verified'):
        raise ValueError('verified requires verify_greedy=true; explicit sd_only requires verify_greedy=false')
    if mode == '3b_only':
        if options['draft_model'] is not None or type(options['draft_tokens']) is not int or options['draft_tokens'] != 0:
            raise ValueError('3b_only requires draft_model=null and draft_tokens=0; no Draft resources allowed')
    else:
        if not isinstance(options['draft_model'], str) or not options['draft_model'].strip():
            raise ValueError('local 1B draft_model path required')
        if type(options['draft_tokens']) is not int or options['draft_tokens'] < 1:
            raise ValueError('positive integer draft_tokens required')
    if config.get('device') != 'cuda' or config.get('precision') not in ('fp16', 'bf16', 'fp32'):
        raise ValueError('SD candidate requires explicit CUDA and floating precision; no fallback')
    from experiments.baselines.rag_baseline.prompts import validate_prompt_version
    validate_prompt_version(config.get('prompt_version'))


def unused_statistics():
    return {'used': False, 'generation_mode': 'not_executed', 'draft_tokens_proposed': None,
            'accepted_tokens': None, 'acceptance_rate': None, 'target_forward_calls': None,
            'output_token_count': None, 'exact_token_match_greedy': None}


class SpeculativeA0:
    def __init__(self, root, config):
        validate_speculative(config)
        from experiments.algorithms.speculative_decoding.compatibility import check_api
        check_api()  # Fail before loading large models on an unreviewed runtime.
        self.config = deepcopy(config)
        self.options = self.config['speculative']
        if config['precision'] == 'fp32':
            from experiments.algorithms.speculative_decoding.numerics import configure
            configure(config)
        self.base = A0Adapter(root, config)
        sd_config = dict(config, draft_model=self.options['draft_model'],
                         standard_draft_tokens=self.options['draft_tokens'])
        self.engine = SDEngine(root, sd_config, with_draft=self.options.get('mode') != '3b_only', adapter=self.base)
        if config['precision'] == 'fp32':
            from experiments.algorithms.speculative_decoding.numerics import bind
            bind(self.engine)
        self.paths = dict(self.base.paths)
        if self.engine.draft_path is not None:
            self.paths['draft_model'] = self.engine.draft_path
        self.identity = dict(self.base.identity, speculative=self.engine.identity,
                             speculative_mode=self.options.get('mode', 'verified'),
                             greedy_verification_enabled=self.options['verify_greedy'],
                             speculative_adapter_sha256=file_hash(Path(__file__)))
        self.original_generate = self.base.llm.generate
        self.last = None
        self.question = None
        self.base.llm.generate = self.generate

    def __getattr__(self, name):
        return getattr(self.base, name)

    def verify_sources(self):
        self.engine.verify_sources()

    def generate(self, prompt, **overrides):
        if overrides:
            raise ValueError('V6 use fixed greedy settings; per-call overrides are not supported')
        start = time.perf_counter()
        from experiments.baselines.rag_baseline.prompts import encode_prompt
        inputs = encode_prompt(self.engine.tokenizer, prompt, return_tensors='pt')
        count = inputs['input_ids'].shape[1]
        limits = [self.engine.target.config.max_position_embeddings]
        if self.engine.draft is not None:
            limits.append(self.engine.draft.config.max_position_embeddings)
        limit = min(limits)
        if count > self.config['max_input_tokens'] or count + self.config['max_new_tokens'] > limit:
            raise ValueError('full prompt has too many tokens for Target/Draft; no truncation allowed')
        inputs = {k: v.to(self.config['device']) for k, v in inputs.items()}
        tokenization = time.perf_counter()-start
        if self.config['precision'] == 'fp32':
            from experiments.algorithms.speculative_decoding.numerics import ensure_memory
            ensure_memory(self.engine, count)
        snapshot = {'scenario_id': uuid.uuid4().hex, 'question': self.question,
                    'input_token_count': count, 'prompt_identity': fingerprint(inputs['input_ids'][0].tolist()),
                    'retrieval_identity': None, 'retrieval_seconds': None,
                    'prompt_and_tokenization_seconds': tokenization, 'shared_preparation_seconds': tokenization}
        if self.options.get('mode') == '3b_only':
            greedy = self.engine.generate(snapshot, inputs, 'SD0', None, 0, False, self.config['seed'])
            if not isinstance(greedy['output_text'], str) or not greedy['output_text'].strip():
                raise ValueError('Target Greedy generation returned an empty answer')
            self.last = dict(unused_statistics(), generation_mode=greedy['generation_mode'],
                             target_model=str(self.base.paths['model']), draft_model=None,
                             final_generation_source='target_greedy', greedy_verification_enabled=False,
                             generation_seconds=None, greedy_verification_seconds=None,
                             greedy_generation_seconds=greedy['generation_seconds'],
                             lossless_status='not_applicable_3b_only', token_mismatch=None, paired_greedy=None,
                             target_forward_calls=greedy['forward_calls']['target'], draft_forward_calls=0,
                             output_token_count=greedy['generated_token_count'], output_token_ids=greedy['output_token_ids'],
                             stop_reason=greedy['stop_reason'], truncated=greedy['reached_token_limit'],
                             tokens_per_second=greedy['tokens_per_second'], raw_generation=greedy,
                             total_generation_seconds=time.perf_counter()-start)
            return greedy['output_text']
        sd = self.engine.generate(snapshot, inputs, 'SD2-1', self.options['draft_tokens'], 0, False, self.config['seed'])
        self.last = {'used': True, 'generation_mode': sd['generation_mode'],
                     'target_model': str(self.base.paths['model']), 'draft_model': str(self.engine.draft_path),
                     'draft_token_limit': self.options['draft_tokens'], 'draft_tokens_proposed': None,
                     'accepted_tokens': None, 'acceptance_rate': None,
                     'acceptance_statistics_status': 'unavailable; forward calls are not accepted-token counts',
                     'target_forward_calls': sd['forward_calls']['target'],
                     'draft_forward_calls': sd['forward_calls']['draft'], 'target_verification_rounds': None,
                     'output_token_count': sd['generated_token_count'], 'output_token_ids': sd['output_token_ids'],
                     'generation_seconds': sd['generation_seconds'], 'tokens_per_second': sd['tokens_per_second'],
                     'stop_reason': sd['stop_reason'], 'truncated': sd['reached_token_limit'],
                     'exact_token_match_greedy': None, 'greedy_verification_seconds': None,
                     'greedy_verification_enabled': self.options['verify_greedy'],
                     'lossless_status': 'not_verified', 'raw_generation': sd}
        if self.options['verify_greedy']:
            baseline = self.engine.generate(snapshot, inputs, 'SD0', None, 0, False, self.config['seed'])
            match = baseline['output_token_ids'] == sd['output_token_ids']
            self.last.update(exact_token_match_greedy=match,
                             greedy_verification_seconds=baseline['generation_seconds'],
                             paired_greedy=baseline, lossless_status='passed_this_request' if match else 'failed')
            selected = sd if match else baseline
            if not isinstance(selected['output_text'], str) or not selected['output_text'].strip():
                raise ValueError('verified Target generation returned an empty answer')
            self.last.update(token_mismatch=not match,
                             final_generation_source='sd' if match else 'target_greedy_fallback',
                             sd_speedup_eligible=match,
                             sd_output_token_count=sd['generated_token_count'],
                             sd_tokens_per_second=sd['tokens_per_second'],
                             output_token_count=selected['generated_token_count'],
                             output_token_ids=selected['output_token_ids'],
                             stop_reason=selected['stop_reason'], truncated=selected['reached_token_limit'],
                             tokens_per_second=sd['tokens_per_second'] if match else None,
                             total_generation_seconds=time.perf_counter()-start)
            return selected['output_text']
        if self.options.get('mode', 'verified') != 'sd_only':
            raise ValueError('Target Greedy verification is required outside explicit sd_only mode')
        if not isinstance(sd['output_text'], str) or not sd['output_text'].strip():
            raise ValueError('Target-verified SD generation returned an empty answer')
        self.last.update(final_generation_source='sd', token_mismatch=None, paired_greedy=None,
                         lossless_status='not_checked_sd_only', sd_speedup_eligible=None,
                         sd_output_token_count=sd['generated_token_count'], sd_tokens_per_second=sd['tokens_per_second'],
                         total_generation_seconds=time.perf_counter()-start)
        return sd['output_text']

    def answer(self, query, *, query_vector=None):
        self.last, self.question = None, query
        embedding = None
        if query_vector is None:
            query_vector, embedding = measured(self.base.embed, query)
        try:
            answer, detail = self.base.answer(query, query_vector=query_vector)
        except Exception as exc:
            exc.speculative_failure = self.last
            raise
        return answer, dict(detail, speculative=self.last, embedding_seconds=embedding,
                            truncated=self.last['truncated'], stop_reason=self.last['stop_reason'])

    def close(self):
        self.base.llm.generate = self.original_generate

from Extraction_pipeline.pipeline_profiler import PipelineProfiler
from Extraction_pipeline.qwen_corrector import repair_prose_from_native

def test_long_ollama_timings_are_not_dropped():
 p=PipelineProfiler()
 p.record_ollama_request(wall_time_s=15,envelope={'total_duration':15000000000,'load_duration':3000000000,'prompt_eval_duration':5000000000,'eval_duration':7000000000},status='success',request_context={'purpose':'math_classification'})
 m=p.requests[0]['ollama_metrics']
 assert m['total_duration_ns']==15000000000
 assert m['eval_duration_ns']==7000000000
 assert p.requests[0]['task_type']=='math_classification'

def test_pdf_glued_accent_phrase_recovery():
 assert repair_prose_from_native('có định nên', 'cốđịnh nên')=='cố định nên'
 assert repair_prose_from_native('có định nên $x=2$', 'cốđịnh nên x=9').endswith('$x=2$')

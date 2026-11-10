"""Measure current classification on a frozen run without rerunning extraction."""
import argparse
import json
import time
import urllib.request
from pathlib import Path
from Extraction_pipeline.qwen_corrector import DEFAULT_QWEN_MODEL, build_classification_prompt, CLASSIFICATION_SCHEMA, fused_labels, normalize_classification


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--model', default=DEFAULT_QWEN_MODEL)
    parser.add_argument('--endpoint', default='http://127.0.0.1:11434')
    parser.add_argument('--limit', type=int, default=0, help='Limit local smoke requests; zero checks all')
    args = parser.parse_args()
    data = json.loads((args.run/'candidate_questions.json').read_text(encoding='utf-8'))
    rows = []
    for question in data['questions'][:args.limit or None]:
        payload = dict(model=args.model, prompt=build_classification_prompt(question),
                       stream=False, format=CLASSIFICATION_SCHEMA, keep_alive='10m',
                       options=dict(temperature=0, num_ctx=4096, num_predict=128))
        if args.model.startswith('qwen3.5:'):
            payload['think'] = False
        start = time.perf_counter()
        req = urllib.request.Request(args.endpoint+'/api/generate',
                data=json.dumps(payload).encode(), headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(req, timeout=180) as response:
            result = json.load(response)
        classified = normalize_classification(json.loads(result['response']))
        if result.get('done_reason') == 'length' or fused_labels(classified) is None:
            raise ValueError('Invalid or truncated classification')
        row = dict(id=question['local_id'], before=question.get('cognitive_level'),
                   after=classified, seconds=round(time.perf_counter()-start, 3),
                   prompt_tokens=result.get('prompt_eval_count'))
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        args.output.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()

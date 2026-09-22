"""Compile every extracted formula with KaTeX and build an offline review page."""
import argparse
import html
import json
import os
from pathlib import Path
import shutil
import subprocess
import re
from .latex_sanitizer import MATH, text_fields
from .math_structure import is_display_math


def render_review(data, output, node_exe=None):
    output = Path(output)
    node = node_exe or os.environ.get('NODE_EXE') or shutil.which('node')
    if not node:
        return {'status': 'not_run', 'reason': 'Node.js not found; set NODE_EXE'}
        
    formulas = []
    locations = []
    for q in data['questions']:
        for field, text in text_fields(q):
            for m in MATH.finditer(text):
                raw_full = m.group(0)
                formula = next(g for g in m.groups() if g is not None)
                is_display = raw_full.startswith('$$') or raw_full.startswith(r'\[') or is_display_math(formula)
                formulas.append({'formula': formula, 'displayMode': is_display})
                locations.append({'id': q['id'], 'field': field, 'formula': formula, 'displayMode': is_display})
                
    runner = Path(__file__).with_name('render_math.cjs')
    process = subprocess.run([node, str(runner)], input=json.dumps(formulas), capture_output=True, text=True, encoding='utf-8')
    if process.returncode:
        return {'status': 'failed', 'reason': process.stderr[-1000:]}
        
    compiled = json.loads(process.stdout)
    errors = [dict(loc, error=res['error']) for loc, res in zip(locations, compiled) if res.get('error')]
    it = iter(compiled)
    
    def plain(text):
        parts = []
        end = 0
        for match in re.finditer(r'!\[[^\]]*\]\(([^)]+)\)', text):
            parts.append(html.escape(text[end:match.start()]))
            path = (output / match[1]).resolve()
            if path.is_relative_to(output.resolve()) and path.is_file():
                parts.append('<img src="' + html.escape(match[1], quote=True) + '" alt="Hình từ PDF">')
            else:
                parts.append(html.escape(match.group()))
            end = match.end()
        parts.append(html.escape(text[end:]))
        return ''.join(parts)
        
    def render_text(text):
        result = []
        end = 0
        for match in MATH.finditer(text):
            result.append(plain(text[end:match.start()]))
            value = next(it)
            result.append(value['html'] or '<mark>' + html.escape(match.group()) + '</mark>')
            end = match.end()
        result.append(plain(text[end:]))
        return ''.join(result)
        
    css = os.path.relpath(Path(__file__).parent / 'vendor/katex/katex.min.css', output).replace('\\', '/')
    parts = [
        '<!doctype html><html lang="vi"><meta charset="utf-8"><title>Kiểm tra đề và LaTeX</title>',
        '<link rel="stylesheet" href="' + html.escape(css) + '">',
        '<style>body{max-width:1100px;margin:40px auto;padding:0 24px;font:16px/1.7 system-ui;color:#17212b}h2{border-top:2px solid #a9bacb;padding-top:24px}.text{white-space:pre-wrap;overflow-wrap:anywhere}img{max-width:95%;max-height:480px}pre{white-space:pre-wrap;background:#edf1f5;padding:14px}.katex{font-size:1.08em}.katex-display{overflow-x:auto}mark{background:#ffd6ce}small{color:#566}</style>',
        '<h1>Đối chiếu đề, đáp án và lời giải</h1><p>LaTeX đã biên dịch bằng KaTeX. Vùng tô đỏ có lỗi cú pháp. Biên dịch thành công không bảo đảm công thức đúng với PDF.</p>'
    ]
    
    for q in data['questions']:
        pages_info = q.get('provenance', {}).get('pages', {})
        parts.append('<h2>' + q['id'] + '</h2><small>Trang PDF: ' + html.escape(json.dumps(pages_info)) + '</small>')
        for field, text in text_fields(q):
            content = render_text(text)
            label = {'question': 'Đề bài', 'solution': 'Lời giải'}.get(field, field.replace('choices.', 'Phương án ').replace('statements.', 'Ý '))
            if text:
                parts.append('<h3>' + html.escape(label) + '</h3><div class="text">' + content + '</div>')
        for image in dict.fromkeys(q.get('question_images', []) + q.get('solution_images', [])):
            if not any(image in value for _, value in text_fields(q)):
                parts.append('<p><img src="' + html.escape(image, quote=True) + '" alt="Hình từ PDF"></p>')
        parts.append('<p>Đáp án: ' + html.escape(str(q.get('answer'))) + '<br>Bloom: ' + html.escape(str(q.get('bloom'))) + '<br>Topic: ' + html.escape(str(q.get('topic'))) + '</p>')
        issues = q.get('review_issues', [])
        parts.append('<pre>' + html.escape('\n'.join(issues) or 'Không có lỗi trong các kiểm tra tự động đã chạy.') + '</pre>')
    parts.append('</html>')
    
    review_html = output / 'review.html'
    review_html.write_text('\n'.join(parts), encoding='utf-8')
    return {
        'status': 'completed',
        'syntax_errors': len(errors),
        'errors': errors
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--output', type=Path, default=Path('output'))
    parser.add_argument('--node-exe')
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding='utf-8'))
    res = render_review(data, args.output, args.node_exe)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

"""MinerU adapter with document-scoped temporary work and provenance (Streamlined without VLM)."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def load_extraction(folder, pdf):
    folder = Path(folder)
    files = list(folder.rglob(pdf.stem + '_content_list.json'))
    if len(files) != 1:
        raise ValueError('Expected exactly one matching MinerU content list')
    file = files[0]
    origins = list(file.parent.glob('*_origin.pdf'))
    if len(origins) != 1 or not same_pdf(origins[0], pdf):
        raise ValueError('Extraction source PDF hash does not match input')
    blocks = json.loads(file.read_text(encoding='utf-8'))
    middle_path = file.with_name(pdf.stem + '_middle.json')
    audit = []
    if middle_path.exists():
        from .hybrid_text import enrich_blocks
        middle = json.loads(middle_path.read_text(encoding='utf-8'))
        blocks, audit = enrich_blocks(blocks, middle, pdf)
        
    pieces, spans, position = [], [], 0
    for block in blocks:
        kind = block.get('type')
        content = ''
        if kind in ('text', 'equation'):
            content = block.get('text', '')
            if block.get('text_level'):
                content = '## ' + content
        elif kind == 'table':
            content = '\n'.join(block.get('table_caption', [])) + '\n' + block.get('table_body', '')
            if not block.get('table_body') and block.get('img_path'):
                content += '\n![](' + block['img_path'] + ')'
            content += '\n' + '\n'.join(block.get('table_footnote', []))
        elif kind == 'image':
            if block.get('img_path'):
                content = '![](' + block['img_path'] + ')'
            content += '\n' + '\n'.join(block.get('image_caption', []) + block.get('image_footnote', []))
        elif kind in ('header', 'footer', 'page_number', 'discarded'):
            continue
        else:
            content = block.get('text', '')
        if not content.strip():
            continue
        content = content.strip() + '\n\n'
        spans.append((position, position + len(content), block.get('page_idx', 0) + 1))
        spans.extend((position, position + len(content), p) for p in block.get('additional_pages', []))
        position += len(content)
        pieces.append(content)
    return ''.join(pieces), spans, file.parent, audit


def same_pdf(a, b):
    if sha256(a) == sha256(b):
        return True
    # MinerU rewrites PDF metadata. Compare every rendered page if bytes differ.
    import pypdfium2 as pdfium
    with pdfium.PdfDocument(str(a)) as first, pdfium.PdfDocument(str(b)) as second:
        if len(first) != len(second):
            return False
        for i in range(len(first)):
            p, q = first[i], second[i]
            try:
                if p.get_size() != q.get_size():
                    return False
                x, y = p.render(scale=1), q.render(scale=1)
                try:
                    if x.to_pil().tobytes() != y.to_pil().tobytes():
                        return False
                finally:
                    x.close()
                    y.close()
            finally:
                p.close()
                q.close()
    return True


def extract_pdf(pdf, destination, mode='ocr', executable=None, extraction_dir=None, reuse_source=False):
    """Extract PDF via MinerU and native text recovery without VLM overhead."""
    destination = Path(destination)
    if reuse_source and (destination / 'source.md').exists():
        manifest_path = destination / 'manifest.json'
        if manifest_path.exists():
            try:
                m_data = json.loads(manifest_path.read_text(encoding='utf-8'))
                if m_data.get('source_sha256') != sha256(pdf):
                    raise ValueError('Existing source cache PDF hash does not match input PDF')
            except ValueError:
                raise
            except Exception:
                pass
        text = (destination / 'source.md').read_text(encoding='utf-8')
        spans_path = destination / 'spans.json'
        if not spans_path.exists():
            raise ValueError('Cannot reuse source: missing spans.json sidecar')
        spans = json.loads(spans_path.read_text(encoding='utf-8'))
        
        # Apply Native Geometry Alignment to recover broken formulas from PDF native layer
        from .native_alignment import align_native_with_pdf
        text, align_audit = align_native_with_pdf(text, spans, pdf)
        if align_audit:
            audit_path = destination / 'extraction_audit.json'
            try:
                existing_audit = json.loads(audit_path.read_text(encoding='utf-8')) if audit_path.exists() else []
            except Exception:
                existing_audit = []
            existing_audit.extend(align_audit)
            audit_path.write_text(json.dumps(existing_audit, ensure_ascii=False, indent=2), encoding='utf-8')
            
        return text, spans
        
    def materialize(folder):
        text, spans, asset_root, audit = load_extraction(folder, pdf)
        from .native_alignment import align_native_with_pdf
        text, align_audit = align_native_with_pdf(text, spans, pdf)
        audit.extend(align_audit)
        
        (destination / 'extraction_audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
        (destination / 'source.md').write_text(text, encoding='utf-8')
        (destination / 'spans.json').write_text(json.dumps(spans, ensure_ascii=False), encoding='utf-8')
        import re
        for name in sorted(set(re.findall(r'!\[[^\]]*\]\(([^)]+)\)', text))):
            source = (asset_root / name).resolve()
            if not source.is_relative_to(asset_root.resolve()):
                raise ValueError('Unsafe image path')
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        return text, spans
        
    if extraction_dir:
        return materialize(extraction_dir)
        
    executable = executable or os.environ.get('MINERU_EXE') or shutil.which('mineru')
    if not executable:
        raise RuntimeError('MinerU not found. Set MINERU_EXE or pass --mineru-exe.')
        
    with TemporaryDirectory(prefix='exam-extraction-') as temp:
        result = subprocess.run(
            [executable, '-p', str(pdf), '-o', temp, '-b', 'pipeline', '-m', mode, '-f', 'True', '-t', 'True'],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding='utf-8', errors='replace'
        )
        if result.returncode:
            raise RuntimeError('MinerU failed: ' + result.stdout[-3000:])
        return materialize(temp)

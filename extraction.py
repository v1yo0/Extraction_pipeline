"""MinerU adapter with document-scoped temporary work and provenance."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
import zipfile


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def is_valid_cache_asset(ref, base_dir):
    """Validate that asset path is relative, stays within base_dir, and exists on disk."""
    if not ref or not base_dir:
        return False
    p = Path(ref)
    if p.is_absolute():
        return False
    base_path = Path(base_dir).resolve()
    try:
        resolved_path = (base_path / p).resolve()
    except Exception:
        return False
    if not resolved_path.is_relative_to(base_path) or resolved_path == base_path:
        return False
    return resolved_path.is_file()


def is_meaningful_block(b, base_dir=None):
    kind = b.get('type')
    if kind in ('header', 'footer', 'page_number', 'discarded'):
        return False

    text = (b.get('text') or '').strip()
    table_body = (b.get('table_body') or '').strip() if kind == 'table' else ''

    # Gather asset references from attributes and markdown image tags
    asset_refs = []
    if b.get('img_path'):
        asset_refs.append(b['img_path'])
    if b.get('asset'):
        asset_refs.append(b['asset'])
    if text:
        for md_img in re.findall(r'!\[[^\]]*\]\(([^)]+)\)', text):
            asset_refs.append(md_img)

    # If any referenced asset is invalid or outside base_dir, the block has broken/unsafe assets
    if asset_refs and not all(is_valid_cache_asset(ref, base_dir) for ref in asset_refs):
        return False

    # For image blocks, must have at least one asset ref and all must be valid within cache
    if kind == 'image':
        return bool(asset_refs) and all(is_valid_cache_asset(ref, base_dir) for ref in asset_refs)

    # For table blocks
    if kind == 'table':
        if table_body:
            return True
        clean_text = re.sub(r'!\[[^\]]*\]\(([^)]+)\)', '', text).strip()
        if clean_text:
            return True
        return bool(asset_refs)

    # For text, equation, or other blocks
    clean_text = re.sub(r'!\[[^\]]*\]\(([^)]+)\)', '', text).strip()
    if clean_text:
        return True

    # If text is solely markdown image embeds with no actual text
    return bool(asset_refs)


def source_page_index(block):
    """Resolve MinerU's zero-based page_idx or one-based page without guessing."""
    page_idx = block.get('page_idx')
    if page_idx is None and block.get('page') is not None:
        page = block['page']
        if not isinstance(page, int) or isinstance(page, bool):
            raise ValueError(f'Invalid MinerU page number: {page!r}')
        page_idx = page - 1
    if not isinstance(page_idx, int) or isinstance(page_idx, bool) or page_idx < 0:
        raise ValueError(f'MinerU block missing valid page index: {page_idx!r}')
    return page_idx


def validate_page_coverage(blocks, pdf_page_count, base_dir=None, blank_pages=None):
    if not blocks:
        raise ValueError('Extraction blocks empty')
    out_of_bounds = []
    has_meaningful_content = set()

    for b in blocks:
        pno = source_page_index(b)
        if pno < 0 or pno >= pdf_page_count:
            out_of_bounds.append(pno + 1)
        else:
            if is_meaningful_block(b, base_dir=base_dir):
                has_meaningful_content.add(pno)

    if out_of_bounds:
        raise ValueError(f'Extraction has blocks outside page range: {sorted(list(set(out_of_bounds)))} (total pages: {pdf_page_count})')

    verified_blank = set(blank_pages or ())
    missing_pages = [p + 1 for p in range(pdf_page_count)
                     if p not in has_meaningful_content and p + 1 not in verified_blank]
    if missing_pages:
        raise ValueError(f'MinerU extraction incomplete: missing pages {missing_pages} of {pdf_page_count}')


def inspect_pdf_pages(blocks, pdf, asset_root):
    """Identify truly blank pages; require MinerU content on every other page."""
    import pymupdf

    asset_root = Path(asset_root)
    covered = {source_page_index(b) for b in blocks
               if is_meaningful_block(b, base_dir=asset_root)}
    blank_pages = []
    events = []
    with pymupdf.open(str(pdf)) as doc:
        for page_idx, page in enumerate(doc):
            if page_idx in covered:
                continue
            native_text = page.get_text('text', sort=True).strip()
            has_visual = bool(page.get_image_info() or page.get_drawings())
            if not native_text and not has_visual:
                blank_pages.append(page_idx + 1)
                events.append({'type': 'verified_blank_pdf_page', 'page': page_idx + 1})
                continue
            raise ValueError(f'MinerU omitted nonblank PDF page {page_idx + 1}')
    return blank_pages, events


def recover_omitted_text_pages(blocks, pdf, asset_root):
    """Recover omitted text-layer pages without pretending MinerU read them.

    Image-only pages still fail the normal coverage check. Recovered pages are
    explicitly marked for source review and cannot pass the publication gate.
    """
    import pymupdf

    covered = {source_page_index(block) for block in blocks
               if is_meaningful_block(block, base_dir=asset_root)}
    events = []
    with pymupdf.open(str(pdf)) as doc:
        for page_idx, page in enumerate(doc):
            if page_idx in covered:
                continue
            native_text = page.get_text('text', sort=True).strip()
            # A header or page number alone cannot recover mathematical content.
            if len(native_text) < 100 or len(native_text.split()) < 15:
                continue
            blocks.append({
                'type': 'text', 'page_idx': page_idx, 'text': native_text,
                'raw_text': native_text, 'source_engine': 'pdf_text_fallback',
                'needs_review_source_recovery': True,
            })
            events.append({'type': 'pdf_text_fallback', 'page': page_idx + 1,
                           'chars': len(native_text)})
    return events


def stabilize_reading_order(blocks):
    """Sort blocks on each page to prevent inverted reading order artifacts from MinerU.

    In particular, MinerU sometimes classifies margin labels (like 'Câu 3:', 'Câu 5:')
    or figures as separate columns/aside-text, putting them at the top of the page
    even when their Y coordinate is halfway down the page (e.g. Y=574, Y=347 vs Y=50).
    """
    if not blocks:
        return blocks

    pages = {}
    for idx, b in enumerate(blocks):
        p = source_page_index(b)
        pages.setdefault(p, []).append((idx, b))

    stabilized = []
    for p in sorted(pages.keys()):
        indexed_blocks = pages[p]
        has_inversion = False
        for i in range(len(indexed_blocks) - 1):
            b1 = indexed_blocks[i][1]
            b2 = indexed_blocks[i + 1][1]
            bbox1 = b1.get('bbox')
            bbox2 = b2.get('bbox')
            if bbox1 and bbox2 and len(bbox1) >= 4 and len(bbox2) >= 4:
                if bbox1[1] > bbox2[1] + 40:
                    has_inversion = True
                    break
        if not has_inversion:
            stabilized.extend([b for _, b in indexed_blocks])
            continue

        ordered = []
        for orig_idx, b in indexed_blocks:
            bbox = b.get('bbox')
            if not bbox or len(bbox) < 4:
                ordered.append(b)
                continue
            inserted = False
            for pos, existing in enumerate(ordered):
                e_bbox = existing.get('bbox')
                if not e_bbox or len(e_bbox) < 4:
                    continue
                if bbox[1] + 15 < e_bbox[1]:
                    ordered.insert(pos, b)
                    inserted = True
                    break
                elif abs(bbox[1] - e_bbox[1]) <= 15 and bbox[0] < e_bbox[0]:
                    ordered.insert(pos, b)
                    inserted = True
                    break
            if not inserted:
                ordered.append(b)
        stabilized.extend(ordered)
    return stabilized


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
    for block in blocks:
        if block.get('type') in ('text', 'equation'):
            block.setdefault('raw_text', block.get('text', ''))

    import pymupdf
    with pymupdf.open(str(pdf)) as doc:
        pdf_page_count = len(doc)

    audit = []
    audit.extend(recover_omitted_text_pages(blocks, pdf, file.parent))
    blank_pages, coverage_audit = inspect_pdf_pages(blocks, pdf, file.parent)
    audit.extend(coverage_audit)
    blocks = stabilize_reading_order(blocks)

    pieces, spans, position = [], [], 0
    block_ir_list = []

    for idx, block in enumerate(blocks):
            kind = block.get('type')
            content = ''
            img_path = block.get('img_path') or block.get('asset')

            # MinerU must supply every visual asset referenced by its content list.
            if kind in ('image', 'table'):
                if img_path and not is_valid_cache_asset(img_path, file.parent):
                    raise ValueError(f'MinerU visual asset missing or unsafe: {img_path}')
                if kind == 'image' and not img_path:
                    raise ValueError(f'MinerU image block {idx + 1} has no asset')

            if kind in ('text', 'equation'):
                content = block.get('text', '')
                if block.get('text_level'):
                    content = '## ' + content
            elif kind == 'table':
                content = '\n'.join(block.get('table_caption', [])) + '\n' + block.get('table_body', '')
                if not block.get('table_body') and img_path:
                    content += '\n![](' + img_path + ')'
                content += '\n' + '\n'.join(block.get('table_footnote', []))
            elif kind == 'image':
                if img_path:
                    content = '![](' + img_path + ')'
                content += '\n' + '\n'.join(block.get('image_caption', []) + block.get('image_footnote', []))
            elif kind in ('header', 'footer', 'page_number', 'discarded'):
                continue
            else:
                content = block.get('text', '')
            if not content.strip():
                continue
            content = content.strip() + '\n\n'
            page_idx = source_page_index(block)
            spans.append((position, position + len(content), page_idx + 1))
            spans.extend((position, position + len(content), p) for p in block.get('additional_pages', []))
            position += len(content)
            pieces.append(content)

            block_ir = {
                'block_id': f"p{page_idx + 1}_b{idx + 1:03d}",
                'page': page_idx + 1,
                'bbox': block.get('bbox', []),
                'reading_order': idx + 1,
                'type': kind,
                'text': content.strip(),
                'asset': img_path if img_path else None,
                'source_engine': block.get('source_engine', 'mineru'),
                # Content-list blocks do not always carry calibrated scores.
                # An invented 1.0 would make uncertain OCR look authoritative.
                'confidence': block.get('confidence')
            }
            for key in (
                'raw_text', 'native_text', 'enrichment_round',
                'math_defragmented', 'needs_review_math_fragment',
                'equation_recovered', 'recovery_reason',
                'needs_review_source_recovery'
            ):
                if key in block:
                    block_ir[key] = block[key]
            block_ir_list.append(block_ir)

    # Validate page completeness and visual assets from MinerU.
    validate_page_coverage(blocks, pdf_page_count, base_dir=file.parent, blank_pages=blank_pages)

    return ''.join(pieces), spans, file.parent, audit, block_ir_list


def same_pdf(a, b):
    return sha256(a) == sha256(b)


def materialize_mineru4_zip(archive_path, pdf, destination):
    """Convert a MinerU Kit ZIP into the legacy cache contract used by load_extraction."""
    try:
        from mineru.parser.base import ParseResult
        from mineru.render import render_content_list
    except ImportError as exc:
        raise RuntimeError('MinerU 4 Python package must be installed in the pipeline environment') from exc

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        middle_json = json.loads(archive.read('middle_json.json').decode('utf-8'))
        result = ParseResult.from_dict(middle_json)
        blocks = render_content_list(result.middle_json)
        if not isinstance(blocks, list):
            raise ValueError('MinerU 4 content list must be a list')
        for name in archive.namelist():
            path = Path(name)
            if not path.parts or path.is_absolute() or '..' in path.parts:
                raise ValueError(f'Unsafe MinerU asset path: {name}')
            if path.parts[0] != 'images' or name.endswith('/'):
                continue
            target = destination / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(name))

    stem = Path(pdf).stem
    (destination / f'{stem}_content_list.json').write_text(
        json.dumps(blocks, ensure_ascii=False), encoding='utf-8'
    )
    shutil.copy2(pdf, destination / f'{stem}_origin.pdf')


def is_mineru4(executable):
    if Path(executable).stem.lower().replace('-', '_') == 'mineru_kit':
        return True
    result = subprocess.run(
        [executable, '--version'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        encoding='utf-8', errors='replace', check=False
    )
    match = re.search(r'MinerU version:\s*(\d+)', result.stdout, re.IGNORECASE)
    return bool(match and int(match.group(1)) >= 4)


def effective_mineru_tier(mode, tier=None):
    """Resolve the quality tier without silently changing an explicit choice."""
    if mode not in ('ocr', 'txt', 'auto'):
        raise ValueError(f'Unsupported MinerU OCR mode: {mode}')
    if tier is not None:
        if tier not in ('flash', 'basic', 'standard', 'advanced'):
            raise ValueError(f'Unsupported MinerU tier: {tier}')
        return tier
    return {'ocr': 'basic', 'txt': 'flash', 'auto': 'standard'}[mode]


def extract_pdf(pdf, destination, mode='ocr', executable=None, tier=None):
    """Extract the PDF through MinerU and require complete source artifacts."""
    destination = Path(destination)
    def materialize(folder):
        text, spans, asset_root, audit, block_ir_list = load_extraction(folder, pdf)
        destination.mkdir(parents=True, exist_ok=True)
        (destination / 'extraction_audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
        (destination / 'source.md').write_text(text, encoding='utf-8')
        (destination / 'spans.json').write_text(json.dumps(spans, ensure_ascii=False), encoding='utf-8')
        (destination / 'blocks.json').write_text(json.dumps(block_ir_list, ensure_ascii=False, indent=2), encoding='utf-8')
        (destination / 'images').mkdir(exist_ok=True)

        import re
        image_refs = set(re.findall(r'!\[[^\]]*\]\(([^)]+)\)', text))
        for b in block_ir_list:
            if b.get('asset'):
                image_refs.add(b['asset'])
        for name in sorted(image_refs):
            source = (asset_root / name).resolve()
            if not source.is_file() or not source.is_relative_to(asset_root.resolve()):
                raise ValueError(f'MinerU asset missing or unsafe: {name}')
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        return text, spans

    executable = (executable or os.environ.get('MINERU_EXE') or
                  shutil.which('mineru-kit') or shutil.which('mineru') or shutil.which('magic-pdf'))
    if not executable:
        raise RuntimeError('MinerU not found. Set MINERU_EXE or pass --mineru-exe.')

    with TemporaryDirectory(prefix='exam-extraction-') as temp:
        mineru4 = is_mineru4(executable)
        if mineru4:
            if Path(executable).stem.lower().replace('-', '_') == 'mineru_kit':
                kit_exe = executable
            else:
                kit_exe = shutil.which('mineru-kit')
                if not kit_exe:
                    sibling = Path(executable).with_name('mineru-kit.exe' if os.name == 'nt' else 'mineru-kit')
                    kit_exe = str(sibling) if sibling.is_file() else None
            if not kit_exe:
                raise RuntimeError('MinerU 4 requires mineru-kit on PATH or --mineru-exe pointing to mineru-kit.')
            command = [kit_exe, 'parse', str(pdf), '--output', temp,
                       '--format', 'zip', '--ocr-mode', mode,
                       '--tier', effective_mineru_tier(mode, tier)]
        else:
            command = [executable, '-p', str(pdf), '-o', temp, '-m', mode]
        result = subprocess.run(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            encoding='utf-8', errors='replace', check=False
        )
        if result.returncode:
            raise RuntimeError('MinerU failed: ' + result.stdout[-3000:])
        if mineru4:
            archive = Path(temp) / f'{Path(pdf).stem}.zip'
            if not archive.is_file():
                raise RuntimeError(f'MinerU 4 did not create expected ZIP: {archive}')
            cache = Path(temp) / 'legacy_cache'
            materialize_mineru4_zip(archive, pdf, cache)
            return materialize(cache)
        return materialize(temp)

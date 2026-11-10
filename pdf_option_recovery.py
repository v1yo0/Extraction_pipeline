"""Source-backed fallback for multiple-choice options lost by OCR."""

from itertools import product
from pathlib import Path
import re


def option_rectangles(page, question_number):
    """Return A-D cells only for a clear PDF row/column option layout."""
    import pymupdf

    hits = page.search_for(f'Câu {int(question_number)}.')
    if len(hits) != 1:
        return {}
    marker = hits[0]
    words = page.get_text('words', sort=True)
    next_y = min((w[1] for w in words if w[4].casefold() == 'câu'
                  and w[1] > marker.y1 + marker.height
                  and abs(w[0] - marker.x0) < marker.height), default=page.rect.y1)
    labels = {key: [] for key in 'ABCD'}
    for w in words:
        key = re.sub(r'[.):]+$', '', w[4])
        if (key in labels and marker.y1 + marker.height * .3 < w[1] < next_y
                and w[0] >= marker.x0 - marker.height):
            labels[key].append(w)
    if any(not values for values in labels.values()):
        return {}

    layouts = []
    for seq in product(*(labels[key][-12:] for key in 'ABCD')):
        heights = [w[3] - w[1] for w in seq]
        unit = sorted(heights)[len(heights) // 2]
        if unit <= 0:
            continue
        rows = []
        for w in seq:
            if rows and abs(w[1] - rows[-1][-1][1]) <= .65 * unit:
                rows[-1].append(w)
            elif not rows or w[1] > rows[-1][-1][1] + .8 * unit:
                rows.append([w])
            else:
                break
        if [len(row) for row in rows] not in ([4], [2, 2], [1, 1, 1, 1]):
            continue
        if any(any(b[0] - a[0] < 2 * unit for a, b in zip(row, row[1:]))
               for row in rows):
            continue
        if len(rows) == 2 and any(abs(rows[0][col][0] - rows[1][col][0]) > 1.5 * unit
                                  for col in range(2)):
            continue
        if len(rows) == 4 and max(w[0] for w in seq) - min(w[0] for w in seq) > 1.5 * unit:
            continue
        # Prefer a compact, lower A-D sequence: diagram vertex labels may occur
        # above the actual choices, but do not form a complete option grid.
        layouts.append((max(w[1] for w in seq), -max(w[1] for w in seq) + min(w[1] for w in seq),
                        rows, unit))
    if not layouts:
        return {}
    _, _, rows, unit = max(layouts, key=lambda item: item[:2])
    rects = {}
    key_index = 0
    for row_index, row in enumerate(rows):
        row_y = min(w[1] for w in row)
        next_row_y = min(w[1] for w in rows[row_index + 1]) if row_index + 1 < len(rows) else next_y
        top = max(marker.y1, row_y - .85 * unit)
        bottom = min(next_y, max(w[3] for w in row) + 1.1 * unit,
                     next_row_y - .65 * unit if row_index + 1 < len(rows) else next_y)
        for col, label in enumerate(row):
            left = max(page.rect.x0, label[0] - .4 * unit)
            right = (row[col + 1][0] - .4 * unit if col + 1 < len(row)
                     else page.rect.x1 - max(0, label[0] - marker.x0) * .1)
            rect = pymupdf.Rect(left, top, right, bottom)
            # Require content beyond the label in every crop. A lone diagram
            # vertex is not an option, even if its letter is A-D.
            content = [w for w in words if w is not label and rect.intersects(
                pymupdf.Rect(w[:4])) and w[0] > label[2] + .1 * unit]
            if not content or rect.width < 3 * unit or rect.height < unit:
                return {}
            rects['ABCD'[key_index]] = rect
            key_index += 1
    return rects if len(rects) == 4 else {}


def recover_incomplete_choices(questions, document, output_dir):
    """Replace a damaged option set with four PDF crops when layout is certain."""
    import pymupdf

    output_dir = Path(output_dir)
    for question in questions:
        if question.get('type') != 'multiple_choice':
            continue
        choices = question.get('choices') or {}
        issues = question.get('review_issues') or []
        if all(choices.get(key, '').strip() for key in 'ABCD') and not any(
                issue.startswith('option_markers_') for issue in issues):
            continue
        for page_number in question.get('provenance', {}).get('pages', {}).get('exam', []):
            if not isinstance(page_number, int) or not 1 <= page_number <= len(document):
                continue
            page = document[page_number - 1]
            rects = option_rectangles(page, question.get('source_question_number', question.get('question_number', 0)))
            if not rects:
                continue
            names = {}
            for key, rect in rects.items():
                filename = f"option_p{question['part']}_q{question['question_number']:02d}_{key}.png"
                relative = f'images/{filename}'
                destination = output_dir / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                page.get_pixmap(matrix=pymupdf.Matrix(2, 2), clip=rect, alpha=False).save(str(destination))
                names[key] = relative
            question['choices'] = {key: f'![]({names[key]})' for key in 'ABCD'}
            question['question_images'] = list(dict.fromkeys(
                question.get('question_images', []) + [names[key] for key in 'ABCD']))
            question.setdefault('provenance', {})['option_crop_evidence'] = {
                'page': page_number, 'rects': {key: list(rect) for key, rect in rects.items()},
                'original_choices': choices}
            question['review_issues'] = sorted(set(issues + ['choices_recovered_from_pdf_crops']) -
                                               {'choices_incomplete_or_empty'})
            break

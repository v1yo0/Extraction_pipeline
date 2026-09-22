"""Recover native Vietnamese text by geometry while retaining recognized LaTeX."""
import re
from statistics import median

SYMBOLS = {'\uf02d':'-', '\uf03d':'=', '\uf02b':'+', '\uf028':'(', '\uf029':')',
           '\uf0a3':r'\le ', '\uf0b3':r'\ge ', '\uf0b9':r'\ne ', '\uf044':r'\Delta ',
           '\uf05e':r'\perp ', '\uf0b0':r'^\circ', '\uf0ce':r'\in '}


def center_inside(char, box, margin=0.5):
    x=(char['x0']+char['x1'])/2; y=(char['top']+char['bottom'])/2
    return box[0]-margin<=x<=box[2]+margin and box[1]-margin<=y<=box[3]+margin


def join_chars(chars):
    chars=sorted(chars,key=lambda c:c['x0'])
    out=[]; previous=None
    for c in chars:
        if previous and c['x0']-previous['x1']>max(1.5,c['size']*.17): out.append(' ')
        out.append(SYMBOLS.get(c['text'],c['text'])); previous=c
    return ''.join(out)


def native_formula(formula, chars):
    # Join fragmented digits only when native text confirms the complete number.
    native=' '.join(join_chars(group) for group in rows(chars))
    def digits(m):
        joined=re.sub(r'\s+','',m.group())
        return joined if re.search(r'(?<!\d)'+re.escape(joined)+r'(?!\d)',native) else m.group()
    return re.sub(r'\d(?:\s+\d)+',digits,formula)


def rows(chars):
    grouped=[]
    for char in sorted(chars,key=lambda c:(round(c['top'],1),c['x0'])):
        for row in grouped:
            if abs(char['top']-median(c['top'] for c in row))<max(2,char['size']*.3):
                row.append(char); break
        else: grouped.append([char])
    return grouped


def recover_block(block, chars, next_chars=None):
    lines=block.get('lines',[])
    if not lines: return None
    recovered=[]; used_chars=set()
    for line in lines:
        box=line['bbox']
        line_chars = next_chars if next_chars is not None and any(s.get('cross_page') for s in line.get('spans', [])) else chars
        overlapping=[c for c in line_chars if center_inside(c,box) and c['text'].strip()]
        selected=[c for c in overlapping if id(c) not in used_chars]
        if overlapping and not selected: continue
        used_chars.update(id(c) for c in selected)
        if not selected:
            recovered.append(' '.join(('$'+s['content']+'$') if s['type'] in ('inline_equation','interline_equation') else s.get('content','') for s in line.get('spans',[])))
            continue
        size=median(c['size'] for c in selected)
        selected=[c for c in selected if c['size']<=max(18,size*1.6) or c['text'] in SYMBOLS or c['text'] in ('[', ']', '{', '}', '(', ')', '', '', '', '', '', '')]
        equations=[s for s in line.get('spans',[]) if s['type'] in ('inline_equation','interline_equation')]
        ordinary=[c for c in selected if not any(center_inside(c,s['bbox']) for s in equations)]
        grouped=rows(ordinary)
        for eq in equations:
            inside=[c for c in selected if center_inside(c,eq['bbox'])]
            value='$'+native_formula(eq.get('content',''),inside)+'$'
            # Position on the surrounding text baseline, preserving reading order.
            cy=(eq['bbox'][1]+eq['bbox'][3])/2
            nearest=min(grouped,key=lambda row:abs(median((c['top']+c['bottom'])/2 for c in row)-cy)) if grouped else None
            if nearest is not None:
                top=median(c['top'] for c in nearest); bottom=median(c['bottom'] for c in nearest)
                nearest.append({'x0':eq['bbox'][0],'x1':eq['bbox'][2],'top':top,'bottom':bottom,'size':size,'text':value})
            else:
                grouped.append([{'x0':eq['bbox'][0],'x1':eq['bbox'][2],'top':eq['bbox'][1],'bottom':eq['bbox'][3],'size':size,'text':value}])
        recovered.extend(join_chars(row) for row in sorted(grouped,key=lambda row:min(c['top'] for c in row)))
    return '\n'.join(recovered)


def enrich_blocks(blocks, middle, pdf):
    import pdfplumber
    audit = []
    with pdfplumber.open(pdf) as doc:
        for page_info in middle['pdf_info']:
            page=page_info['page_idx']; width,height=page_info['page_size']
            chars=doc.pages[page].chars
            candidates=[b for b in page_info['para_blocks'] if b.get('type') in ('text','title','list','interline_equation')]
            for item in blocks:
                if item.get('page_idx')!=page or item.get('type') not in ('text','equation'): continue
                bbox=item.get('bbox')
                if not bbox or not candidates: continue
                scaled=[bbox[0]*width/1000,bbox[1]*height/1000,bbox[2]*width/1000,bbox[3]*height/1000]
                target=min(candidates,key=lambda b:sum(abs(a-c) for a,c in zip(b['bbox'],scaled)))
                if sum(abs(a-c) for a,c in zip(target['bbox'],scaled))>15: continue
                value=recover_block(target,chars,doc.pages[page+1].chars if page+1<len(doc.pages) else None)
                if any(s.get('cross_page') for line in target.get('lines',[]) for s in line.get('spans',[])):
                    item['additional_pages'] = [page+2]
                if value and value != item.get('text'):
                    audit.append({
                        'page': page + 1,
                        'bbox': bbox,
                        'before': item.get('text', ''),
                        'after': value,
                        'reason': 'native_pdfplumber_enrichment'
                    })
                    item['text']=value
    return blocks, audit

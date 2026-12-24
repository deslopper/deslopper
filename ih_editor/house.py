"""The writer's named prose corrections for the IH lexical layer."""
import re
TERMS = ("measured", "evaluation protocol", "protocol", "validated", "matched", "supplies",
         "supplied", "random floor", "purpose-designed", "learned evidence", "learned controller",
         "gating", "gates", "cue", "readout", "suite")

def findings(text):
    rows = []
    for term in TERMS:
        for match in re.finditer(r'(?<!\w)'+re.escape(term)+r'(?!\w)',text,flags=re.I):
            rows.append({'id':f'ih_wording:{term}:{match.start()}', 'source':'ih_wording',
                         'family':'lexical_term', 'key':term, 'span':match.group(),
                         'anchor':f'char:{match.start()}:{match.end()}',
                         'text':'Named prose correction. Inspect this occurrence in context.'})
    return rows

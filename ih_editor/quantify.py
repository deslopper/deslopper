"""Weights and finding classification from the frozen IH runner."""
import collections, hashlib, math, re

function_words = set(('a an the is are was were be been being it its this that these those then than thus so as of in on at to for into from by with without before after over through while what which who how when where why two one own right still yet also very more most such each other any all both here there not no can may must should will would could').split())
def classify(finding):
    src = str(finding.get('source', '')).split(':')[0]
    key_value = str(finding.get('key', ''))
    term = key_value.split(':')[-1].strip().lower()
    if finding.get('status') == 'author_review':
        return 'author_review', finding.get('disposition_reason') or 'relation requires contextual review'
    if finding.get('family') == 'aggregate':
        return 'aggregate', 'aggregate measurement'
    if src == 'punctuation':
        return 'aggregate', 'per-100-word rate; corroboration only'
    if 'et al' in term or 'et al' in key_value:
        return 'inapplicable', 'standard citation format'
    if src in ('chat_word_lists','vocabulary_contrast','tfidf_keyness','era_lexicon','collocations'):
        words = re.findall(r'[a-z]+', term)
        if words and all(word in function_words for word in words):
            return 'aggregate', 'function-word frequency signal; corroboration only'
    return 'actionable', ''

ratio = {'tfidf_keyness':3.80,'collocations':4.78,'era_lexicon':3.30,'human_ngram':2.00,'sentence_rules:D1':2.77,'sentence_rules:E1':1.74,'academic_discourse':1.38}
human_rate = {'tfidf_keyness':3.67,'collocations':0.20,'era_lexicon':1.62,'human_ngram':1.21,'sentence_rules:D1':0.17,'sentence_rules:E1':0.60,'academic_discourse':0.70}
def family(finding):
    src = str(finding.get('source', '')).split(':')[0]
    key_head = str(finding.get('key', '')).split(':')[0]
    return 'sentence_rules:' + key_head if src == 'sentence_rules' and key_head in ('D1','E1') else src
def quantify(draft, source, findings):
    scored = [
        f for f in findings
        if f.get('applicability') == 'actionable'
        and family(f) in ratio
    ]
    counts = collections.Counter(family(f) for f in scored)
    words = max(1, len(draft.split()))
    rates = {name: counts.get(name, 0) * 100 / words for name in ratio}
    raw_weighted_mass = sum(counts.get(name, 0) * math.log(ratio[name]) for name in ratio)
    index = raw_weighted_mass * 100 / words
    items = collections.defaultdict(list)
    for finding in scored:
        items[family(finding)].append(str(finding.get('key', '')))
    slop = {
        'source_text_sha256': hashlib.sha256(source.encode('utf-8')).hexdigest(),
        'text_sha256': hashlib.sha256(draft.encode('utf-8')).hexdigest(),
        'words': words,
        'source_words': len(source.split()),
        'word_count_change': words - len(source.split()),
        'word_count_ratio': words / max(1, len(source.split())),
        'slop_index': index,
        'raw_weighted_finding_mass': raw_weighted_mass,
        'scored_finding_count': sum(counts.values()),
        'scored_family_counts': dict(counts),
        'all_source_counts': dict(collections.Counter(str(f.get('source', '')).split(':')[0] for f in findings)),
        'all_family_counts': dict(collections.Counter(str(f.get('family', '')) for f in findings)),
        'applicability_counts': dict(collections.Counter(str(f.get('applicability', '')) for f in findings)),
        'human_index': sum(human_rate[name] * math.log(ratio[name]) for name in ratio),
        'rate_per100w': rates,
        'human_rate_per100w': human_rate,
        'items': items,
        'paper_repetition_exempts_finding': False,
    }
    return slop

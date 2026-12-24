"""Run the community academic-ML analyzer with the frozen IH scoring rules."""
import json
import os
from pathlib import Path
from . import github_scan, house, normalize, quantify

from functools import lru_cache

@lru_cache(maxsize=1)
def initialize(assets):
    evidence = assets/'evidence'
    for filename,variable in [('human_ngram.json','DESLOP_NGRAM_REF'),
                              ('opaque_modifier_reference.json','DESLOP_OPAQUE_MODIFIER_REF')]:
        path = evidence/filename
        if not path.is_file(): raise FileNotFoundError(path)
        os.environ[variable] = str(path)
    os.environ.setdefault('HF_HUB_OFFLINE','1')
    os.environ.setdefault('CUDA_VISIBLE_DEVICES','')
    nlp = assets/'nlp'
    if nlp.is_dir():
        for key, folder in [('HF_HOME',nlp),('NLTK_DATA',nlp/'nltk_data'),('STANZA_RESOURCES_DIR',nlp/'stanza_resources')]:
            os.environ.setdefault(key,str(folder))
    from deslopper import native_rewrite as nr, paragraph_loop as loop
    from deslopper.artifacts import load_artifacts
    tools = load_artifacts()
    engine = tools.pop('engine_dims')
    analyzer = nr.SuiteAnalyzer(use_gpu=False)
    register = nr.implemented_engine_capabilities()[0]
    if analyzer.engine.nlp is None:
        raise ValueError('The en_core_web_trf parser could not load: '+str(analyzer.engine.errors.get('spacy')))
    return loop,tools,engine,analyzer,register,evidence

def analyze(assets,text,original,paper,index,paper_id,reference_mode='academic_ml',calibration=None):
    if not text or not original or original not in paper:
        raise ValueError('Supply a nonempty paragraph and its verbatim original in --paper')
    if index < 0: raise ValueError('Paragraph index must be zero or greater')
    loop,tools,engine,analyzer,register,evidence=initialize(assets)
    updated = paper.replace(original,text,1)
    section = loop.infer_section(text,index,whole_paper=updated)[0]
    known = {'abstract','introduction','related_work','method','results','discussion','limitations','conclusion','unknown'}
    if section not in known:
        section = {'experiments':'results','experiment':'results','evaluation':'results','methods':'method',
                   'background':'related_work'}.get(section,'unknown')
    _, rows = loop.collect_all_findings(text,analyzer,paper_id,index,section=section,
                                   reference=engine.data['reference'],register=register,artifacts=tools,
                                   context={'ih_calibrated':True,'whole_paper':updated})
    findings,gaps = normalize.normalize({'findings':{r['id']:r for r in rows}},text)
    findings.extend(github_scan.scan(text,evidence/'github_slop_lists.json'))
    findings.extend(house.findings(text))
    for finding in findings:
        finding['applicability'],finding['applicability_evidence']=quantify.classify(finding)
    errors = [r['text'] for r in rows if r['key']=='artifact_error' or str(r.get('key')).startswith('target_error')]
    from importlib.metadata import version
    from . import slop_index
    measured = slop_index.extract_features(text, slop_index.load_coefficients(), analyzer=analyzer)
    custom = json.loads(Path(calibration).read_text(encoding='utf-8')) if calibration else None
    current_score = slop_index.score_features(
        measured['features'], measured['words'], slop_index.load_coefficients(), custom, reference_mode)
    finding_index = quantify.quantify(text,original,findings)
    result = {'tool_version':'0.4.0rc0',
              'section':section,
              'artifacts_loaded':sorted(tools), 'artifact_errors':errors, 'parser_errors':dict(analyzer.engine.errors),
              'parser_backends':dict(analyzer.engine.backends),
              'slop_index':current_score, 'finding_index':finding_index,
              'findings':findings, 'normalization_gaps':gaps}
    return result

def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    text = args.text.read_text(encoding='utf-8').strip()
    original = args.original.read_text(encoding='utf-8').strip() if args.original else text
    paper = args.paper.read_text(encoding='utf-8') if args.paper else original
    if not text or not original or original not in paper:
        raise ValueError('Supply a nonempty paragraph and its verbatim original in --paper')
    result=analyze(args.assets,text,original,paper,args.index,args.paper_id,
                   getattr(args,'reference_mode','academic_ml'),getattr(args,'calibration',None))
    if args.reference:
        from .reference import distribution
        terms=sorted({str(f['key']).split(':')[-1].strip().lower() for f in result['findings']
                      if f['source'].split(':')[0] in {'tfidf_keyness','era_lexicon','collocations','github_slop_lists'}})
        result['user_reference_usage']={term:distribution(args.reference,term,'user') for term in terms}
    with args.output.open('x',encoding='utf-8') as out:
        json.dump(result,out,indent=1,ensure_ascii=False,default=str)
    print(json.dumps({'slop_index':result['slop_index']['slop_index'],
                      'categories':result['slop_index']['categories'],
                      'artifact_errors':result['artifact_errors'],
                      'parser_errors':result['parser_errors'],'output':str(args.output)}))
    return 0

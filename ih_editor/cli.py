"""Deslopper analysis, reference retrieval, calibration and optional local models."""
import argparse
import json
import os
from pathlib import Path

from .detectors import MODELS


def _calibrate(args):
    from . import slop_index
    if args.output.exists():
        raise FileExistsError(args.output)
    coefficients = slop_index.load_coefficients(args.coefficients)
    rows = slop_index.paragraphs_from_directory(args.directory)
    if len(rows) < args.minimum_paragraphs:
        raise ValueError("reference corpus has %d paragraphs; at least %d are required" %
                         (len(rows), args.minimum_paragraphs))
    from deslopper.native_rewrite import SuiteAnalyzer
    from deslopper.artifacts.plugins.discourse_models import RSTArtifact
    analyzer = SuiteAnalyzer(want_benepar=False, use_gpu=False)
    parser = RSTArtifact()._parser()
    vectors, sizes, failures = [], [], []
    for row_id, text in rows:
        try:
            measured = slop_index.extract_features(text, coefficients, analyzer, parser)
            vectors.append(measured["features"]); sizes.append(measured["words"])
        except Exception as exc:
            failures.append({"id": row_id, "error": "%s: %s" % (type(exc).__name__, exc)})
    if len(vectors) < args.minimum_paragraphs:
        raise ValueError("only %d paragraphs produced complete measurements" % len(vectors))
    result = slop_index.fit_reference(vectors, sizes, coefficients, str(args.directory.resolve()))
    result["measurement_failures"] = failures
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "paragraphs": len(vectors),
                      "failures": len(failures), "unavailable_features": len(result["unavailable"])}))
    return 0


def _score(args):
    from . import slop_index
    if args.output.exists():
        raise FileExistsError(args.output)
    result = slop_index.score_text(args.text.read_text(encoding="utf-8"), args.coefficients,
                                   args.calibration, args.reference_mode)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                           encoding="utf-8")
    print(json.dumps({"slop_index": result["slop_index"], "categories": result["categories"],
                      "output": str(args.output)}))
    return 0


def _setup(args):
    from . import config
    data = {
        "reference_mode": args.reference_mode,
        "assets": str(args.assets),
        "detectors": bool(args.detectors),
        "user_corpus": str(args.user_corpus.resolve()) if args.user_corpus else None,
        "user_reference": str(args.user_reference.resolve()) if args.user_reference else None,
        "user_calibration": str(args.user_calibration.resolve()) if args.user_calibration else None,
        "contact": "https://github.com/deslopper/deslopper/issues",
    }
    if args.reference_mode in {"user", "combined"}:
        if not args.user_corpus or not args.user_reference or not args.user_calibration:
            raise ValueError("user and combined modes require --user-corpus, --user-reference and --user-calibration")
        from . import reference
        reference.add_reference(args.user_corpus, args.user_reference)
        calibration_args = argparse.Namespace(directory=args.user_corpus, output=args.user_calibration,
                                              coefficients=args.coefficients,
                                              minimum_paragraphs=args.minimum_paragraphs)
        _calibrate(calibration_args)
    target = config.save(data, args.config)
    print(json.dumps({"config": str(target), "reference_mode": args.reference_mode,
                      "detectors": bool(args.detectors)}))
    return 0


def build_parser():
    from . import config
    parser = argparse.ArgumentParser(description=__doc__, prog="deslopper")
    parser.add_argument('--assets', type=Path)
    parser.add_argument('--config', type=Path, default=config.default_config_path())
    sub = parser.add_subparsers(dest='cmd', required=True)

    setup = sub.add_parser('setup', help='Create one project configuration and optional user calibration')
    setup.add_argument('--reference-mode', choices=config.REFERENCE_MODES, default='academic_ml')
    setup.add_argument('--user-corpus', type=Path)
    setup.add_argument('--user-reference', type=Path)
    setup.add_argument('--user-calibration', type=Path)
    setup.add_argument('--detectors', action='store_true')
    setup.add_argument('--coefficients', type=Path, default=None)
    setup.add_argument('--minimum-paragraphs', type=int, default=20)

    detect = sub.add_parser('detect', help='Run the seven optional local models on JSONL text records')
    detect.add_argument('--model', choices=MODELS, action='append', help='Repeat to select models. Default: all seven.')
    detect.add_argument('input', type=Path); detect.add_argument('output', type=Path)

    analysis = sub.add_parser('analyze', help='Run the complete writing analysis and current slop index')
    analysis.add_argument('text', type=Path); analysis.add_argument('output', type=Path)
    analysis.add_argument('--paper', type=Path); analysis.add_argument('--reference', type=Path)
    analysis.add_argument('--original', type=Path); analysis.add_argument('--index', type=int, default=0)
    analysis.add_argument('--paper-id', type=int, default=0)
    analysis.add_argument('--reference-mode', choices=config.REFERENCE_MODES)
    analysis.add_argument('--calibration', type=Path)

    score = sub.add_parser('score', help='Compute the six-category slop index')
    score.add_argument('text', type=Path); score.add_argument('output', type=Path)
    score.add_argument('--reference-mode', choices=config.REFERENCE_MODES)
    score.add_argument('--calibration', type=Path)
    score.add_argument('--coefficients', type=Path, default=None)

    calibrate = sub.add_parser('calibrate', help='Calibrate the score to a directory of user reference papers')
    calibrate.add_argument('directory', type=Path); calibrate.add_argument('output', type=Path)
    calibrate.add_argument('--coefficients', type=Path, default=None)
    calibrate.add_argument('--minimum-paragraphs', type=int, default=20)

    ref = sub.add_parser('add-reference', help='Index local UTF-8 text papers')
    ref.add_argument('directory', type=Path); ref.add_argument('output', type=Path)
    lookup = sub.add_parser('retrieve', help='Retrieve complete paragraphs and neighboring text by role')
    lookup.add_argument('query'); lookup.add_argument('--role', required=True)
    lookup.add_argument('--collection', choices=['pre2023','carlini','user'], default='pre2023')
    lookup.add_argument('--reference', type=Path); lookup.add_argument('--limit', type=int, default=3)
    lookup.add_argument('--out', type=Path, required=True)
    usage = sub.add_parser('usage', help='Look up a word or phrase in writing evidence and reference corpora')
    usage.add_argument('term'); usage.add_argument('--reference', type=Path)
    sub.add_parser('lists', help='Print the permissively licensed bundled prose lists')
    install = sub.add_parser('install', help='Install the shared workspace skill')
    install.add_argument('client', choices=['codex','claude','antigravity']); install.add_argument('workspace', type=Path)
    verify = sub.add_parser('verify', help='Verify asset files against release manifests')
    verify.add_argument('--group', choices=['models','corpus','evidence','nlp','all'], default='all')
    fetch = sub.add_parser('fetch', help='Restore a pinned asset group from a local or Hub snapshot')
    fetch.add_argument('group', choices=['models','corpus','evidence','nlp'])
    choice = fetch.add_mutually_exclusive_group(required=True)
    choice.add_argument('--repo'); choice.add_argument('--snapshot', type=Path)
    fetch.add_argument('--revision')
    parser.add_argument('--version', action='version', version='deslopper 0.4.0rc1')
    return parser


def main(argv=None):
    from . import config, slop_index
    parser = build_parser(); args = parser.parse_args(argv)
    saved = config.load(args.config, required=False)
    args.assets = config.resolve_assets(saved, args.assets)
    if args.cmd != 'fetch' or args.repo is None:
        os.environ.setdefault('HF_HUB_OFFLINE', '1')
        os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
    os.environ.setdefault('CUDA_VISIBLE_DEVICES','')
    nlp_assets = args.assets / 'nlp'
    if nlp_assets.is_dir():
        os.environ.setdefault('HF_HOME', str(nlp_assets))
        os.environ.setdefault('NLTK_DATA', str(nlp_assets / 'nltk_data'))
        os.environ.setdefault('STANZA_RESOURCES_DIR', str(nlp_assets / 'stanza_resources'))
    coefficients = slop_index.DEFAULT_COEFFICIENTS
    if hasattr(args, 'coefficients') and args.coefficients is None:
        args.coefficients = coefficients
    if hasattr(args, 'reference_mode') and args.reference_mode is None:
        args.reference_mode = saved.get('reference_mode', 'academic_ml')
    if hasattr(args, 'calibration') and args.calibration is None and saved.get('user_calibration'):
        args.calibration = Path(saved['user_calibration'])
    if hasattr(args, 'reference') and args.reference is None and saved.get('user_reference'):
        args.reference = Path(saved['user_reference'])
    try:
        if args.cmd == 'setup': return _setup(args)
        if args.cmd == 'calibrate': return _calibrate(args)
        if args.cmd == 'score': return _score(args)
        if args.cmd == 'fetch':
            from .assets import restore
            return restore(args)
        if args.cmd == 'lists':
            data = json.loads((args.assets/'evidence/github_slop_lists.json').read_text(encoding='utf-8'))
            print('\n'.join(row['normalized'] for row in data['terms'])); return 0
        if args.cmd == 'detect':
            if saved and not saved.get('detectors', False):
                raise ValueError('local models are optional and disabled in this project configuration')
            from .detectors import run
            return run(args)
        if args.cmd == 'analyze':
            from .analysis import run
            return run(args)
        from . import reference
        return reference.dispatch(args)
    except (FileNotFoundError, FileExistsError, ValueError, ImportError, RuntimeError) as error:
        parser.exit(2, 'deslopper: %s\n' % error)

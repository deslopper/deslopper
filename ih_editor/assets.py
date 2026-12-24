"""Copy a release asset group from a local snapshot or immutable Hub revision."""
from pathlib import Path
import hashlib
import json
import os
import re
import shutil
import tempfile
from .retrieval import sha256

def accepts(pins,group,digest):
    expected=pins[group]
    return digest in expected if isinstance(expected,list) else digest==expected

def restore(args):
    group=args.group
    pins=json.loads(Path(__file__).with_name('asset-lock.json').read_text(encoding="utf-8"))
    if args.snapshot:
        source=(args.snapshot/group).resolve()
    else:
        if not args.revision or not re.fullmatch(r'[a-fA-F0-9]{40}',args.revision):
            raise ValueError('Pass a full 40-character Hub commit with --revision')
        from huggingface_hub import snapshot_download
        folder=snapshot_download(repo_id=args.repo,repo_type='model' if group=='models' else 'dataset',
                                 revision=args.revision,allow_patterns=[group+'/*'])
        source=Path(folder)/group
    manifest=source/'manifest.json'
    if not accepts(pins,group,sha256(manifest)):
        raise ValueError(f'The {group} manifest differs from the one pinned in this wheel')
    files=json.loads(manifest.read_text(encoding="utf-8"))
    dest=args.assets/group
    args.assets.mkdir(parents=True,exist_ok=True)
    if dest.exists():
        verify(group,dest,pins)
        if sha256(dest/'manifest.json')!=sha256(manifest):
            raise FileExistsError('This path contains a different verified corpus. Choose another asset directory.')
        print(dest); return
    with tempfile.TemporaryDirectory(dir=args.assets) as tmp:
        stage=Path(tmp)/group;stage.mkdir()
        for row in files:
            relative=Path(row['file'])
            if relative.is_absolute() or '..' in relative.parts: raise ValueError('Invalid asset path')
            target=stage/relative
            target.parent.mkdir(parents=True,exist_ok=True)
            # Snapshot manifests may describe Hugging Face cache links. Copy the
            # resolved bytes so restored assets are portable to Windows and network drives.
            if 'link' in row:
                link=row['link']
                resolved=(source/relative).parent/link
                if Path(link).is_absolute() or not resolved.resolve().is_relative_to(source):
                    raise ValueError(f'Invalid asset link: {relative}')
                shutil.copyfile(resolved.resolve(),target)
            else: shutil.copyfile(source/relative,target)
        shutil.copyfile(manifest,stage/'manifest.json')
        verify(group,stage,pins)
        try: stage.rename(dest)
        except OSError:
            if not dest.is_dir(): raise
            verify(group,dest,pins)
            if sha256(dest/'manifest.json')!=sha256(manifest): raise FileExistsError(dest)
    print(dest)

def verify(group,folder,pins):
    manifest=folder/'manifest.json'
    if not accepts(pins,group,sha256(manifest)):
        raise ValueError(f'Manifest mismatch for {group}')
    rows=json.loads(manifest.read_text(encoding="utf-8"))
    for row in rows:
        path=folder/row['file']
        if 'link' in row:
            if not path.is_file():
                raise ValueError(f'Linked asset missing: {path}')
            if row.get('bytes') is not None and path.stat().st_size != row['bytes']:
                raise ValueError(f'Asset size mismatch: {path}')
            if row.get('sha256') and sha256(path) != row['sha256']:
                raise ValueError(f'Asset digest mismatch: {path}')
        elif path.stat().st_size!=row['bytes'] or sha256(path)!=row['sha256']:
            raise ValueError(f'Asset digest mismatch: {path}')
    print(f'{group}: {len(rows)} entries verified')

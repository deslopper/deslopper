"""User reference collections, evidence lookup, skill installation and asset checks."""
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import tempfile
from . import retrieval

def open_index(path):
    return sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)

def add_reference(directory, output):
    if output.exists():
        raise FileExistsError(output)
    if not directory.is_dir():
        raise ValueError(f'Reference directory does not exist: {directory}')
    from .documents import iter_documents, paragraphs
    papers = list(iter_documents(directory))
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        db = Path(tmp)/'reference.sqlite'
        conn = sqlite3.connect(db)
        try:
            conn.executescript("""
                CREATE TABLE paragraphs(row_id INTEGER PRIMARY KEY, collection TEXT, source_line INTEGER,
                    paragraph_index INTEGER, doc_id TEXT, era INTEGER, field TEXT, text TEXT, text_sha256 TEXT);
                CREATE INDEX doc ON paragraphs(collection, doc_id, paragraph_index);
                CREATE VIRTUAL TABLE paragraphs_fts USING fts5(text, content='paragraphs',content_rowid='row_id',tokenize='porter unicode61');
                CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);
            """)
            count = 0
            for line, (paper, document_text) in enumerate(papers,1):
                for idx, text in enumerate(paragraphs(document_text)):
                    text=text.strip()
                    if not text: continue
                    count+=1
                    conn.execute('INSERT INTO paragraphs VALUES(NULL,?,?,?,?,?,?,?,?)',
                         ('user',line,idx,paper.relative_to(directory).as_posix(),None,'user',text,
                          hashlib.sha256(text.encode()).hexdigest()))
            if not count: raise ValueError('No paragraphs found. Use PDF, UTF-8 text, Markdown, or LaTeX documents with paragraph boundaries.')
            conn.execute("INSERT INTO paragraphs_fts(paragraphs_fts) VALUES('rebuild')")
            conn.execute("INSERT INTO metadata VALUES('user_rows',?)",(str(count),))
            conn.commit()
        finally:
            conn.close()
        os.replace(db,output)
    print(json.dumps({'paragraphs':count,'index':str(output)}))

def distribution(db, term, collection):
    tokens=re.findall(r"[^\W_]+",term,re.UNICODE)
    if not tokens: return None
    phrase='"'+' '.join(tokens)+'"'
    # FTS supplies candidates. The surface check distinguishes literal uses from Porter stems.
    surface=re.compile(r'(?<!\w)'+r'\s+'.join(map(re.escape,term.split()))+r'(?!\w)',re.I)
    with open_index(db) as c:
        def paper_id(doc):
            return re.sub(r'^(?:six_|iclrref_arx_)','',doc) if collection=='pre2023' else doc
        c.create_function('paper_id',1,paper_id)
        n,docs=c.execute('SELECT count(*),count(DISTINCT paper_id(doc_id)) FROM paragraphs WHERE collection=?',(collection,)).fetchone()
        hits=0; spans=0; authors=set()
        for doc,text in c.execute('SELECT p.doc_id,p.text FROM paragraphs_fts f JOIN paragraphs p ON p.row_id=f.rowid WHERE paragraphs_fts MATCH ? AND p.collection=?',(phrase,collection)):
            matches=len(surface.findall(text))
            if matches:
                spans+=1; hits+=matches; authors.add(paper_id(doc))
    return {'uses':hits,'paragraphs_with_term':spans,'paragraphs':n,'papers_with_term':len(authors),'papers':docs}

def usage(args):
    from deslopper.artifacts import BUNDLED
    term=' '.join(args.term.lower().split())
    if not term: raise ValueError('Supply a word or phrase')
    result={'term':term,'collections':{'pre2023':distribution(args.assets/'corpus/reference.sqlite',term,'pre2023')}}
    if args.reference:
        result['collections']['user']=distribution(args.reference,term,'user')
    for name in ['tfidf_keyness','collocations','era_lexicon','user_corrections']:
        d=json.loads((Path(BUNDLED)/(name+'.json')).read_text(encoding="utf-8"))['data']
        entries=d.get('terms',d.get('entries',{}))
        if isinstance(entries,dict):
            result[name]=entries.get(term)
        elif name=='user_corrections':
            result[name]=[e for e in entries if any(re.search(p,term,re.I) for p in e.get('patterns',[]))]
        else: result[name]=[e for e in entries if e.get('term')==term]
    grams=json.loads((args.assets/'evidence/human_ngram.json').read_text(encoding="utf-8"))
    result['human_ngram']={k:grams[k].get(term,0) for k in ('unigram','bigram','trigram') if k in grams}
    print(json.dumps(result,ensure_ascii=False))

def install(args):
    skill=Path(__file__).parent/'skill'
    group='.claude' if args.client=='claude' else '.agents'
    parent=args.workspace/group/'skills'
    parent.mkdir(parents=True,exist_ok=True)
    dest=parent/'deslopper'
    if dest.exists():
        if dest.is_dir() and all((dest/p.name).is_file() and p.read_bytes()==(dest/p.name).read_bytes() for p in skill.glob('*.md')):
            print(dest); return
        raise FileExistsError(f'A different skill exists at {dest}')
    import shutil
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        new=Path(tmp)/'ih-editor';shutil.copytree(skill,new)
        new.rename(dest)
    print(dest)

def dispatch(args):
    if args.cmd=='install': return install(args)
    if args.cmd=='add-reference': return add_reference(args.directory,args.output)
    if args.cmd=='usage': return usage(args)
    if args.cmd=='retrieve':
        user=args.collection=='user'
        if user and args.reference is None: raise ValueError('Supply --reference for your user index')
        db=args.reference if user else args.assets/'corpus/reference.sqlite'
        if user: digest=retrieval.sha256(db)
        else:
            files=json.loads((args.assets/'corpus/manifest.json').read_text(encoding="utf-8"))
            digest=next(r['sha256'] for r in files if r['file']=='reference.sqlite')
        return retrieval.main(['--index',str(db),'--index-sha256',digest,'--collection',args.collection,'--role',args.role,
                               '--query',args.query,'--limit',str(args.limit),'--output',str(args.out)])
    from .assets import verify
    pins=json.loads(Path(__file__).with_name('asset-lock.json').read_text(encoding="utf-8"))
    groups=list(pins) if args.group=='all' else [args.group]
    for group in groups:
        verify(group,args.assets/group,pins)

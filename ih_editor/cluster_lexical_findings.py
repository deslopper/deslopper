#!/usr/bin/env python3
from __future__ import annotations
import argparse,hashlib,json,re
from collections import defaultdict
from pathlib import Path
LEXICAL={"chat_word_lists","vocabulary_contrast","tfidf_keyness","era_lexicon","collocations","human_ngram","github_slop_lists"}
def source(f):return str(f.get("source","")).split(":")[0]
def term(f):return str(f.get("key","")).split(":")[-1].strip().casefold()
def sentences(text):
 out=[]
 for m in re.finditer(r"[^.!?]+(?:[.!?]+|$)",text):
  s=m.group(0).strip()
  if s:out.append((m.start(),m.end(),s))
 return out
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--suite",type=Path,required=True);ap.add_argument("--text",type=Path,required=True);ap.add_argument("--output",type=Path,required=True);a=ap.parse_args();obj=json.load(open(a.suite));fs=obj.get("findings",[]) if isinstance(obj,dict) else obj;text=a.text.read_text(encoding="utf-8").strip();ss=sentences(text);groups=defaultdict(list)
 for f in fs:
  if source(f) not in LEXICAL or f.get("applicability")!="actionable":continue
  raw=f.get("raw") if isinstance(f.get("raw"),dict) else {};occ=raw.get("occurrences") if isinstance(raw.get("occurrences"),list) else []
  spans=[]
  for x in occ:
   if not isinstance(x,dict) or "start" not in x or "end" not in x:continue
   start,end=int(x["start"]),int(x["end"])
   if start<0 or end>len(text) or start>=end:continue
   actual=text[start:end];supplied=str(x.get("text",actual))
   if supplied.casefold()!=actual.casefold():continue
   spans.append((start,end,actual))
  if not spans:
   q=(str(f.get("span") or f.get("text") or term(f))).strip()
   if q:
    parts=[re.escape(z) for z in q.split()];body=r"\s+".join(parts);left=r"(?<![A-Za-z0-9])" if q[:1].isalnum() else "";right=r"(?![A-Za-z0-9])" if q[-1:].isalnum() else "";matches=list(re.finditer(left+body+right,text,re.I))
    if len(matches)==1:spans=[(matches[0].start(),matches[0].end(),matches[0].group(0))]
  if not spans:
   groups[("unlocated_or_ambiguous",str(f.get("id")))].append((f,None));continue
  for start,end,surface in spans:
   si=next((i for i,(x,y,_) in enumerate(ss) if x<=start<y),-1);key=(si,start,end,surface.casefold());groups[key].append((f,(start,end,surface)))
 rows=[]
 for n,(key,items) in enumerate(sorted(groups.items(),key=lambda x:str(x[0])),1):
  f0,span=items[0];si=key[0] if isinstance(key[0],int) else -1;sentence=ss[si][2] if isinstance(si,int) and si>=0 else "";ids=[];families=[];reasons=[]
  for f,_ in items:ids.append(str(f.get("id")));families.append(source(f));reasons.append({"id":str(f.get("id")),"family":source(f),"key":str(f.get("key")),"raw":f.get("raw")})
  gid="lexical-group:"+hashlib.sha256((str(key)+"|"+"|".join(sorted(ids))).encode()).hexdigest()[:16];rows.append({"group_id":gid,"sentence_index":si,"sentence":sentence,"span":{"start":span[0],"end":span[1],"text":span[2]} if span else None,"detector_ids":sorted(ids),"families":sorted(set(families)),"family_reasons":reasons,"decision":"unassessed_new","retrieval_evidence_ids":[],"suite_distributions":{}})
 out={"schema":"lexical-occurrence-groups/1","text_sha256":hashlib.sha256(text.encode()).hexdigest(),"raw_detector_occurrences":sum(len(x["detector_ids"]) for x in rows),"actual_occurrence_groups":len(rows),"groups":rows};a.output.write_text(json.dumps(out,indent=2,ensure_ascii=False)+"\n", encoding="utf-8");print(json.dumps({k:out[k] for k in ("text_sha256","raw_detector_occurrences","actual_occurrence_groups")}))
if __name__=="__main__":main()

import json, sys, collections, re, os, statistics as st, hashlib
D=sys.argv[1]
def load(f): return [json.loads(l) for l in open(os.path.join(D,f),encoding='utf-8')]
tr,te=load('train.jsonl'),load('test.jsonl')
print("keys",set(k for r in tr for k in r),set(k for r in te for k in r))
print("n",len(tr),len(te))
# options count
print("nopts train",collections.Counter(len(r['options_bn']) for r in tr))
print("nopts test",collections.Counter(len(r['options_bn']) for r in te))
ans=collections.Counter(r['answer'] for r in tr); print("answer dist",sorted(ans.items()), {k:round(v/len(tr)*100,2) for k,v in sorted(ans.items())})
# chi-square uniform
exp=len(tr)/5; chi=sum((v-exp)**2/exp for v in ans.values()); print("chi2 uniform",round(chi,2))
# missing images
for name,rs in [('train',tr),('test',te)]:
    miss=[r['id'] for r in rs if not os.path.exists(os.path.join(D,r['image']))]
    print(name,"missing imgs",len(miss))
    ql=[len(r['question_bn']) for r in rs]; qw=[len(r['question_bn'].split()) for r in rs]
    ol=[len(o) for r in rs for o in r['options_bn']]
    print(name,"q chars mean/med/min/max",round(st.mean(ql),1),st.median(ql),min(ql),max(ql),"q words mean",round(st.mean(qw),1),"opt chars mean/med/max",round(st.mean(ol),1),st.median(ol),max(ol))
    dupq=collections.Counter(r['question_bn'] for r in rs)
    print(name,"unique questions",len(dupq),"top",dupq.most_common(8))
    dupopt=sum(1 for r in rs if len(set(r['options_bn']))<len(r['options_bn'])); print(name,"rows with duplicate options",dupopt)
    empty=sum(1 for r in rs for o in r['options_bn'] if not o.strip()); print(name,"empty opts",empty)
    eng=sum(1 for r in rs if re.search(r'[A-Za-z]',r['question_bn'])); print(name,"q containing latin",eng)
    dig=sum(1 for r in rs if all(re.fullmatch(r'[\d০-৯\.,\s%/-]+',o.strip()) for o in r['options_bn'])); print(name,"all-numeric options",dig)
# answer-length bias
pos_long=collections.Counter(); pos_short=collections.Counter(); hit_long=hit_short=0
for r in tr:
    L=[len(o) for o in r['options_bn']]; a='ABCDE'.index(r['answer'])
    if L[a]==max(L): hit_long+=1
    if L[a]==min(L): hit_short+=1
print("answer is longest",round(hit_long/len(tr)*100,1),"% shortest",round(hit_short/len(tr)*100,1),"%")
# rank of answer length
ranks=collections.Counter()
for r in tr:
    L=[len(o) for o in r['options_bn']]; a='ABCDE'.index(r['answer'])
    ranks[sorted(L,reverse=True).index(L[a])+1]+=1
print("answer length rank (1=longest)",sorted(ranks.items()))
# option-word overlap: answer most overlapping with other options?
def toks(s): return set(s.split())
hit=0
for r in tr:
    O=r['options_bn']; sc=[sum(len(toks(o)&toks(p)) for p in O if p is not o) for o in O]
    if sc['ABCDE'.index(r['answer'])]==max(sc) and max(sc)>0: hit+=1
print("answer max overlap w/ others",round(hit/len(tr)*100,1))
# question-in-option overlap
hit=0
for r in tr:
    q=toks(r['question_bn']); sc=[len(toks(o)&q) for o in r['options_bn']]
    if max(sc)>0 and sc['ABCDE'.index(r['answer'])]==max(sc): hit+=1
print("answer max overlap w/ question",round(hit/len(tr)*100,1))
# question type by keyword
kws={'কোন জেলা':'district','কোথায়':'where','কী লেখা':'OCR text','কত':'count/number','কোন':'which','কী':'what','কে ':'who','কেন':'why','কি ':'what(alt)'}
for name,rs in [('train',tr),('test',te)]:
    c=collections.Counter()
    for r in rs:
        q=r['question_bn']
        t=next((v for k,v in kws.items() if k in q),'other'); c[t]+=1
    print(name,"qtype",c.most_common())
# first word / interrogative
fw=collections.Counter(r['question_bn'].split()[0] for r in tr); print("first words",fw.most_common(15))
# option-set reuse & train-test overlap
trq=set(r['question_bn'] for r in tr); teq=set(r['question_bn'] for r in te)
print("question overlap train-test", len(trq&teq))
trset={tuple(sorted(r['options_bn'])):r for r in tr}
ov=[r for r in te if tuple(sorted(r['options_bn'])) in trset]; print("test rows with identical option set in train",len(ov))
ov2=[r for r in te if (r['question_bn'],tuple(sorted(r['options_bn']))) in {(x['question_bn'],tuple(sorted(x['options_bn']))) for x in tr}]; print("identical q+opts",len(ov2))
# answer text frequency: options that appear often as correct
atext=collections.Counter(r['options_bn']['ABCDE'.index(r['answer'])] for r in tr)
otext=collections.Counter(o for r in tr for o in r['options_bn'])
print("most frequent answers",atext.most_common(15))
print("most frequent options",otext.most_common(15))
# per-option prior: for options appearing >=5 times, correctness rate
rate=[(o,atext[o]/otext[o],otext[o]) for o in otext if otext[o]>=8]
rate.sort(key=lambda x:-x[1]); print("high correct-rate options",[(o,round(p,2),n) for o,p,n in rate[:12]])
print("low",[(o,round(p,2),n) for o,p,n in rate[-8:]])
# image hash duplicates
def h(p): return hashlib.md5(open(os.path.join(D,p),'rb').read()).hexdigest()
th={}; 
for r in tr: th.setdefault(h(r['image']),[]).append(r['id'])
eh={}
for r in te: eh.setdefault(h(r['image']),[]).append(r['id'])
print("train dup image groups",sum(1 for v in th.values() if len(v)>1),"rows",sum(len(v) for v in th.values() if len(v)>1))
print("test dup image groups",sum(1 for v in eh.values() if len(v)>1))
cross=set(th)&set(eh); print("exact same image in train & test: hashes",len(cross),"test rows",sum(len(eh[k]) for k in cross))
# among those, same question?
trmap={r['id']:r for r in tr}; temap={r['id']:r for r in te}
same=0
for k in cross:
    for t in eh[k]:
        for s in th[k]:
            if trmap[s]['question_bn']==temap[t]['question_bn']: same+=1
print("cross dup image AND same question",same)

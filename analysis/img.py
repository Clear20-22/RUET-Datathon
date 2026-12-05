import sys,os,json,statistics as st
from PIL import Image
D=sys.argv[1]
for sp in ['train','test']:
    W=[];H=[];S=[];modes={}
    for l in open(os.path.join(D,sp+'.jsonl')):
        p=os.path.join(D,json.loads(l)['image'])
        try:
            im=Image.open(p); w,h=im.size; W.append(w);H.append(h); modes[im.mode]=modes.get(im.mode,0)+1
        except Exception as e: modes['ERR']=modes.get('ERR',0)+1
        S.append(os.path.getsize(p)/1024)
    q=lambda a:[round(x) for x in st.quantiles(a,n=10)]
    print(sp,"W med",st.median(W),"H med",st.median(H),"W deciles",q(W),"H deciles",q(H),"minWH",min(W),min(H),"maxWH",max(W),max(H),"small<224",sum(1 for w,h in zip(W,H) if min(w,h)<224),"KB med",round(st.median(S)),"modes",modes)

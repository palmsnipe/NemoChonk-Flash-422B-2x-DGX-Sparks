"""Local two-rank test. Hash output, never run generated code."""
import concurrent.futures as cf
import hashlib
import json
import sys
import threading
import time
import urllib.request as http

url, mode, *names = sys.argv[1:]
mask = int(mode)
if mask not in (-1, 0, 1, 4, 5, 8, 9, 12, 13) or not names:
    raise SystemExit("Expected a supported serving mask and one or more workloads")
def get(path):
    with http.urlopen(url + '/' + path, timeout=15) as r:
        return r.read()

def metrics():
    return {s[0].split(':')[-1]:float(s[1]) for line in get("metrics").decode().splitlines()
            if line.startswith("tensorfold:") and len(s:=line.split())==2}

h = json.loads(get('health'))
assert (h['max_batch_size'],h['context_length'],h['pool_tokens'])==(8,524288,4194304)
assert json.loads(get('vision/status'))['healthy']
jobs=['parse RFC-style CSV with quoted fields','build a prefix trie with prefix lookup',
      'find shortest paths in a weighted graph','implement a bounded TTL cache',
      'merge sorted logs with duplicate removal','implement a lazy sliding window',
      'topologically sort package dependencies','schedule tasks with deadlines']
def run(i,kind,bar,limit):
    extra={}
    if kind=='rewrite':
        src=''.join(f'const item_{i}_{j} = {100+j};\n' for j in range(10))
        text='Replace the value 105 with 905. Return the complete file including all other lines unchanged. No fences or explanation.\n'+src
        extra['prediction']={'type':'content','content':src}
    elif kind=='edit':
        src=''.join(f'def price_{i}_{j}(x):\n    return x * {j+3} + {i+1}\n\n' for j in range(22))
        text='Reproduce this Python module exactly. Only change the last function to return 0. No commentary or fences. Start with def.\n\n'+src
        extra['prediction']={'type':'content','content':src}
    elif kind=='tool':
        text=f'Use the tool files.lookup exactly once with path "demo{i}.py" and marker "a}}b". No other text.'
        extra['tools']=[dict(type='function',function=dict(name='files.lookup',description='Look up the specified file.',parameters=dict(type='object',properties={'path':{'type':'string'},'marker':{'type':'string'}},required=['path','marker'])))]
    else:
        text=f'Project {i}. Write a Python 3 module to {jobs[i]}. Include type hints and six unit tests. Return only Python source.'
        if kind.startswith('mixed') and i==7:
            text=kind+' archive:\n'+''.join(f'Item {k} is value {k%31}.\n' for k in range(700))+text
    body=dict(messages=[dict(role='user',content=text)],max_tokens=limit,model=h['model'],
              stream=True,stream_options={'include_usage':True},seed=751+i,
              temperature=0.6 if kind!='tool' else 0,top_p=0.95,reasoning_effort='none',**extra)
    if mask>=0: body['q45_serving']=mask
    req=http.Request(url+'/v1/chat/completions',json.dumps(body).encode(),{'Content-Type':'application/json'})
    bar.wait(10)
    if kind.startswith('mixed') and i==7: time.sleep(.4)
    start=time.perf_counter()
    parts=[]; stamps=[]; toolname=''; args=''; usage={}; finish=None; done=False
    with http.urlopen(req,timeout=180) as r:
        for line in r:
            if not line.startswith(b'data:'):continue
            data=line[5:].strip()
            if data==b'[DONE]':done=True;break
            event=json.loads(data)
            if event.get('usage'): usage=event['usage']
            for c in event.get('choices',[]):
                if c.get('finish_reason'):finish=c['finish_reason']
                d=c.get('delta',{})
                piece=(d.get('reasoning_content') or '')+(d.get('content') or '')
                if piece: stamps.append(time.perf_counter());parts.append(piece)
                for call in d.get('tool_calls',[]):
                    fn=call.get('function',{})
                    toolname+=fn.get('name') or ''
                    args+=fn.get('arguments') or ''
                    stamps.append(time.perf_counter())
    end=time.perf_counter()
    assert done and stamps and usage and finish in ('stop','length','tool_calls'),(i,finish,usage,done)
    if kind=='tool':
        assert finish=='tool_calls' and toolname=='files.lookup' and json.loads(args)=={'path':f'demo{i}.py','marker':'a}b'}, (toolname,args,finish)
    content=''.join(parts)+toolname+args
    correct=None
    if kind=='rewrite':
        correct=(finish=='stop' and content.strip()==src.replace('105','905').strip())
    return (start,stamps[0],end,usage['completion_tokens'],hashlib.sha256(content.encode()).hexdigest(),
            max([0]+[b-a for a,b in zip(stamps,stamps[1:])]),usage.get('prompt_tokens_details',{}).get('cached_tokens',0),correct)

def wave(kind,n,limit):
    bar=threading.Barrier(n)
    pre=metrics()
    assert pre['requests_running']==pre['requests_waiting']==0
    with cf.ThreadPoolExecutor(n) as pool:
        rows=list(pool.map(lambda i:run(i,kind,bar,limit),range(n)))
    post=metrics()
    delta={k:round(v-pre.get(k,0),5) for k,v in post.items() if k in ('requests_started_total','mtp_wide8_rounds_total','mtp_accepted_total','mtp_drafted_total') or k.startswith('q45_') and '{' not in k}
    assert delta['requests_started_total']==n
    for key in ('gap_count','gap_ns_total','drafted_total','accepted_total'):
        delta[key]=int(sum(v-pre.get(k,0) for k,v in post.items() if k.startswith('q45_'+key+'{')))
    dur=max(r[2] for r in rows)-min(r[1] for r in rows)
    print(json.dumps(dict(mode=mask,job=kind,n=n,tps=None if kind=="tool" else round(sum(r[3]-1 for r in rows)/dur,2),
          wall=round(max(r[2] for r in rows)-min(r[0] for r in rows),3),
          ttft_ms=[round(1000*(r[1]-r[0])) for r in rows],gap_ms=round(1000*max(r[5] for r in rows)),
          tokens=[r[3] for r in rows],cached=sum(r[6] for r in rows),correct=[r[7] for r in rows],hashes=[r[4] for r in rows],stats=delta)),flush=True)

for kind in names:
    if kind=='tool':wave(kind,4,120)
    elif kind=='rewrite':wave(kind,8,180)
    elif kind=='editquick':wave('edit',8,128)
    elif kind=='warm':wave('code',8,12)
    elif kind.startswith('mixed'):wave(kind,8,96)
    elif kind=='quick':wave('code',8,96)
    else:
        wave(kind,8,12)
        for n in ([8] if kind=='edit' else [1,2,4,8]):
            wave(kind,n,128 if kind=='edit' else 96)

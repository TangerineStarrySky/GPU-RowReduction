"""Render the published exp01 results without CUDA or manuscript sources."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median

import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt, font_manager as fm
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, ScalarFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / 'runs/exp01'
DOC = ROOT / 'build' / 'paper'
P = DOC / 'overleaf'
PNG = DOC / 'paper-figures'
fonts = {entry.name for entry in fm.fontManager.ttflist}
font = next((name for name in ('Microsoft YaHei', 'Noto Sans CJK SC', 'SimHei')
             if name in fonts), None)
navy, teal, rust, gray = '#243E59','#00796E','#B45227','#60758B'
mpl.rcParams.update({'font.family':font or 'sans-serif','font.size':9,'axes.titlesize':10,
    'axes.titleweight':'bold','axes.labelsize':9,'axes.unicode_minus':False,
    'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#A0ABBA',
    'text.color':'#162F42','xtick.color':navy,'ytick.color':navy,'axes.labelcolor':navy,
    'axes.axisbelow':True,'grid.color':'#DAE2EA','grid.linewidth':.65,
    'pdf.fonttype':42,'legend.frameon':False,'legend.fontsize':9,
    'xtick.major.size':0,'ytick.major.size':0})
ops = ('softmax','rmsnorm')
names = ('Softmax','RMSNorm')
methods = ('naive','triton','torch')
def data(name):
    with (D/name).open() as f:
        return list(csv.DictReader(f))

def index(name,extra=False):
    rows=data(name)
    out={(r['op'],int(r['m']),int(r['n']))+((r['method'],) if extra else ()):r for r in rows}
    assert len(out)==len(rows)
    return out

def grid(table):
    shapes=[(m,n) for op,m,n,*_ in table if op==ops[0]]
    return list(dict.fromkeys(shapes))

base=index('baseline.csv')
calls=index('nsight-baseline/calls.csv',True)
switch=index('nsight-switch/pairs.csv')
test=index('refined/shapes.csv')
first=index('holdout.csv')
extra=index('supplement/shapes.csv')
triples=defaultdict(list)
for r in data('refined/triples.csv'):
    triples[r['op'],int(r['m']),int(r['n'])].append(r)
cal={}
for file in ['calibrate.jsonl','refined/extra.jsonl']:
    for line in (D/file).read_text().splitlines():
        r=json.loads(line)
        assert r['status']=='ok'
        cal[r['op'],r['m'],r['n'],r['method']]=r['median_us']
ms=sorted({k[1] for k in cal})
ns=sorted({k[2] for k in cal})
assert list(map(len,(base,calls,switch,first,test,extra,cal)))==[96,42,42,80,144,30,1184]
assert len(triples)==144 and all(len(a)==3 for a in triples.values())

def save(fig,stem):
    paths = [PNG/(stem+'.png')]
    if stem not in {'multi', 'warpgain'}:
        paths.insert(0, P/'figures'/(stem+'.pdf'))
    for path in paths:
        fig.savefig(path,dpi=210,bbox_inches='tight',pad_inches=.05,facecolor='white')
    plt.close(fig)

def pair(height=2.32,share=True):
    fig,axs=plt.subplots(1,2,figsize=(7.35,height),sharey=share)
    for ax,title in zip(axs,names):
        ax.set_title(title, pad=6)
        ax.grid(axis='y')
    return fig,axs

def legend(fig,ax,n):
    fig.legend(*ax.get_legend_handles_labels(),loc='upper center',ncol=n,bbox_to_anchor=(.52,1.03))
    fig.subplots_adjust(top=.74,left=.09,right=.99,bottom=.16,wspace=.11)

def equal():
    fig,axs=pair(2.42)
    shapes=grid(calls)[:4]
    assert {m*n for m,n in shapes}=={65536}
    for op,a in zip(ops,axs):
        for k,label,col,mk in zip(methods,['朴素 CUDA','Triton','PyTorch'],[navy,teal,rust],['s','o','^']):
            vals=[float(base[op,m,n][k+'_us']) for m,n in shapes]
            a.plot(range(4),vals,lw=1.65,ms=5,marker=mk,label=label,color=col)
            if k=='naive':
                for i,x in enumerate(vals):
                    a.annotate(f'{x:.0f}',(i,x),xytext=(0,5),textcoords='offset points',ha='center',fontsize=8)
        a.set(xticks=range(4),xticklabels=[f'{m}×{n}' for m,n in shapes],yscale='log',
              ylim=(6,2100),xlim=(-.28,3.28))
        a.set_yticks([10,30,100,300,1000])
        a.yaxis.set_major_formatter(ScalarFormatter())
        a.yaxis.set_minor_locator(FixedLocator([]))
    axs[0].set_ylabel('耗时（μs，对数轴）')
    legend(fig,axs[0],3)
    save(fig,'equal')

def rms():
    fig,axs=plt.subplots(1,2,figsize=(7.35,1.72))
    for a,(m,n),limit in zip(axs,[(256,1024),(4096,4096)],[84,2620]):
        a.set_title(f'{m} × {n}',pad=4)
        a.grid(axis='x')
        for i,method in enumerate(['triton','torch']):
            r=calls['rmsnorm',m,n,method]
            active,gap=float(r['active_us']),float(r['gap_us'])
            a.barh(i,active,height=.53,color=teal,label='内核执行' if not i else None)
            a.barh(i,gap,left=active,height=.53,color=rust,label='内核间隙' if not i else None)
            txt=f'{active:.2f}' if not i else f'{active:.2f} + {gap:.2f}'
            a.text(active+gap+.018*limit,i,txt,va='center',fontsize=8.4,ha='left')
        a.set(yticks=[0,1],yticklabels=['Triton','PyTorch'],ylim=(1.55,-.55),
              xlim=(0,limit),xticks=[0,20,40,60] if m==256 else [0,500,1000,1500,2000])
        a.spines['bottom'].set_visible(False)
    fig.subplots_adjust(top=.65,wspace=.31,left=.085,right=.96,bottom=.17)
    fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.51,1.07),ncol=2)
    save(fig,'rms')

def cross():
    fig,axs=pair(2.45)
    widths=data('nsight-switch/widths.csv')
    for op,a in zip(ops,axs):
        a.axhline(1,color=gray,ls='--',lw=1.1)
        rows=[r for r in widths if r['op']==op]
        for k,col,mk,label in [('kernel',teal,'o','单内核执行'),('event',rust,'s','连续调用')]:
            v=[float(r[k+'_block_over_warp']) for r in rows]
            a.plot(v,marker=mk,color=col,lw=1.8,ms=5,label=label)
            for i,t in enumerate(v):
                above=(k=='kernel')
                if i==4 and op==ops[0]:above=not above
                if i==3 and op==ops[1]:above=not above
                a.annotate(f'{t:.2f}',(i,t),xytext=(0,7 if above else -12),
                           textcoords='offset points',ha='center',color=col,fontsize=8)
        a.set(xticks=range(len(rows)),xticklabels=[r['n'] for r in rows],
              yticks=[.5,1,1.5,2,2.5],ylim=(.26,2.85),xlim=(-.28,4.28))
    axs[0].set_ylabel('Block 耗时 / Warp 耗时')
    legend(fig,axs[0],2)
    save(fig,'cross')

def ranked():
    fig,axs=pair(2.3)
    for a,op in zip(axs,ops):
        rows=sorted([v for k,v in test.items() if k[0]==op],key=lambda v:float(v['block_ratio']))
        a.axhline(1,color=gray,lw=1,ls='--')
        for k,col,mk,label in [('block',gray,'s','仍用 Block'),('warp',teal,'o','选择 Warp')]:
            pts=[(i+1,float(r['block_ratio'])) for i,r in enumerate(rows) if r['current']==k]
            a.scatter(*zip(*pts),s=12,marker=mk,color=col,label=label,linewidth=0)
        a.set(xlim=(-1,74),xticks=[1,12,24,36,48,60,72],yticks=[.8,1,1.2,1.4,1.6,1.8,2],
              ylim=(.70,2.16))
    axs[0].set_ylabel('固定 Block / 三段策略')
    legend(fig,axs[0],2)
    save(fig,'ranked')

def matrix(stem,ms,ns,value,limits,outline=None):
    fig,axs=plt.subplots(1,2,figsize=(7.35,.85+len(ms)*.30),layout='constrained')
    cmap=LinearSegmentedColormap.from_list('ratio',['#a34122','#fff0d8','#f6f7f9','#b3dfdc','#00635e'])
    for a,op,title in zip(axs,ops,names):
        bounds=limits[ops.index(op)]
        norm=TwoSlopeNorm(1,*bounds)
        mat=[[value(op,m,n) for n in ns] for m in ms]
        im=a.imshow(mat,cmap=cmap,norm=norm,aspect='auto')
        for i,m in enumerate(ms):
            for j,n in enumerate(ns):
                val=mat[i][j]
                if outline and outline(op,m,n):
                    a.add_patch(Rectangle((j-.47,i-.47),.94,.94,facecolor='none',edgecolor=navy,lw=1))
                a.text(j,i,f'{val:.2f}',ha='center',va='center',fontsize=8,
                       color='white' if not .105<norm(val)<.88 else '#122B3B')
        a.set(title=title,xticks=range(len(ns)),xticklabels=ns,yticks=range(len(ms)),
              yticklabels=ms,xlabel='行长 N',ylabel='行数 M')
        a.tick_params(axis='x',labelrotation=35,labelsize=8)
        a.tick_params(axis='y',labelsize=8)
        for sp in a.spines.values():sp.set_visible(False)
    save(fig,stem)

def multi():
    fig,axs=pair(2.65)
    for a,op in zip(axs,ops):
        a.axhline(1,color=gray,ls='--')
        for n,col,mk in [(8192,navy,'s'),(24576,rust,'^'),(32768,teal,'o')]:
            a.plot([cal[op,m,n,'block']/cal[op,m,n,'multi'] for m in ms],lw=1.35,marker=mk,
                   color=col,label=f'N = {n}',ms=3.5)
        a.set(xticks=range(16),xticklabels=ms,ylim=(.22,1.42),yticks=[.4,.6,.8,1,1.2,1.4])
        a.tick_params(axis='x',labelrotation=60,labelsize=7.7)
    axs[0].set_ylabel('Block / Multi-Block')
    legend(fig,axs[0],3)
    fig.subplots_adjust(bottom=.23)
    save(fig,'multi')

def plots():
    if not font:
        raise SystemExit('Chinese font required: install Noto Sans CJK SC, Microsoft YaHei or SimHei, '
                         'or use --tables-only.')
    for folder in (P/'figures', PNG):
        folder.mkdir(parents=True, exist_ok=True)
    equal()
    rms()
    cross()
    ranked()
    multi()
    matrix('libraries',[8,24,32,64,256,4096],[64,256,512,1024,2048,4096,8192,16384],
           lambda op,m,n:float(base[op,m,n]['torch_us'])/float(base[op,m,n]['triton_us']),
           [(.48,1.72),(.5,8.1)])
    matrix('policy',[12,160,304,368,464,576,800,1152,1536],[128,384,768,1024,1280,1536,2048],
           lambda op,m,n:float(test[op,m,n]['original_ratio']),[(.76,1.4)]*2,
           outline=lambda op,m,n:test[op,m,n]['changed']=='True')
    matrix('warpgain',ms,ns[:8],lambda op,m,n:cal[op,m,n,'block']/cal[op,m,n,'warp'],
           [(.4,2.6)]*2)

def tables():
    """Render both formats from the same rounded cells."""
    latex = {
        '1': ('baseline', 48), '2': ('profile', 42), '3': ('warp-block', 42),
        '9': ('softmax-1', 35), '10': ('softmax-2', 37),
        '11': ('rmsnorm-1', 35), '12': ('rmsnorm-2', 37),
    }
    (P/'tables').mkdir(parents=True, exist_ok=True)
    md=['# Softmax 与 RMSNorm 逐形状实验结果','']
    def tab(tag,title,note,head,rows,groups=()):
        rows=list(rows)
        width=len(head)
        assert all(len(r)==width for r in rows)
        if tag in latex:
            stem, expected = latex[tag]
            assert len(rows) == expected and width == 10
            lines = ['% Generated by scripts/paper_assets.py from exp01, E' + tag]
            last = None
            for row in rows:
                # Separate adjacent row counts, or the three implementations of one shape.
                group = row[:{'2': 3, '3': 2}.get(tag, 1)]
                if last is not None and group != last:
                    lines.append(r'\addlinespace[2.4pt]')
                lines.append(' & '.join(map(str, row)) + r' \\')
                last = group
            (P/'tables'/(stem+'.tex')).write_text('\n'.join(lines)+'\n')
        caption='E'+tag+'　'+title
        md.extend(['## '+caption,'',note,''])
        if groups:
            mdhead=[label+' '+h for label,h in zip([l for n,l in groups for _ in range(n)],head)]
        else:mdhead=head
        md.extend(['| '+' | '.join(mdhead)+' |','|'+'---:|'*width])
        for row in rows:
            md.append('| '+' | '.join(map(str,row))+' |')
        md.append('')

    def fmt(r,fields,d=2):
        return [f'{float(r[k]):.{d}f}' for k in fields.split()]
    tab('1','两种算子的全部基线耗时',
        '每个算子 48 种形状，每行对应 3 种实现。单位为 μs。CUDA 列为朴素实现，均取连续调用的单次中位耗时。比值为 PyTorch 耗时除以 Triton 耗时。',
        ['M','N']+['CUDA','Triton','PyTorch','比值']*2,
        ([m,n]+sum([fmt(base[o,m,n],'naive_us triton_us torch_us')+
          [f"{float(base[o,m,n]['torch_us'])/float(base[o,m,n]['triton_us']):.3f}"] for o in ops],[])
         for m,n in grid(base)),[(2,'输入'),(4,'Softmax'),(4,'RMSNorm')])
    lab={'naive':'CUDA','triton':'Triton','torch':'PyTorch'}
    tab('2','三种基线的 Nsight 采集结果',
        'S 表示 Softmax，R 表示 RMSNorm。前四项时间单位均为 μs。Event 来自独立计时，执行、间隙和跨度分别为一次前向内的内核时长之和、内核间空隙和首尾跨度，三者分别取中位数。末列为每元素全局读写扇区量，单位为字节。',
        ['算子','M','N','实现','内核数','Event','执行','间隙','跨度','字节/元素'],
        ([o[0].upper(),m,n,lab[k],r['kernels']]+fmt(r,'event_us active_us gap_us span_us sectors_bytes_per_element')
         for (o,m,n,k),r in calls.items()))
    tab('3','Warp 与 Block 的全部配对结果',
        'S 表示 Softmax，R 表示 RMSNorm。两组内核时间均来自 Systems，单位为 μs。指令为每行执行的 Warp 级动态指令数，占用率用百分数表示。末列为独立 Event 计时的 Block 耗时除以 Warp 耗时，可能与单内核时间比不同。',
        ['算子','M','N']+['时间','指令','占用率']*2+['比值'],
        ([o[0].upper(),m,n]+sum([fmt(r,k+'_us')+fmt(r,k+'_instructions_per_row',0)+fmt(r,k+'_occupancy_pct')
         for k in ('warp','block')],[])+fmt(r,'event_block_over_warp',3)
         for (o,m,n),r in switch.items()),
         [(3,'输入'),(3,'Warp'),(3,'Block'),(1,'Event')])
    for j,o in enumerate(ops):
        rows=[]
        for m,n in grid(first):
            r=first[o,m,n]
            times=fmt(r,'naive_us warp_us block_us multi_us adaptive_us')
            if n<=2048:times[3]='—'
            rows.append([m,n,r['selected'].title()]+times+fmt(r,'naive_speedup block_speedup',3))
        tab(str(j+4),names[j]+' 第一轮独立验证',
            '前 28 行为常规输入，后 12 行为不规则输入。时间单位为 μs。选择列给出两段策略实际调用的内核。N 不超过 2048 时分段复用 Block，以横线表示。末两列分别为朴素 CUDA、固定 Block 耗时除以两段策略耗时。',
            ['M','N','选择','朴素','Warp','Block','分段','两段','朴素/两段','Block/两段'],
            rows)
    results=[]
    for o in ops:
        for m,n in grid(extra):
            r=extra[o,m,n]
            measurements=[v for v in data('supplement/measurements.csv') if v['op']==o and
                          (int(v['m']),int(v['n']))==(m,n)]
            assert len(measurements)==3
            results.append([o[0].upper(),m,n,r['selected'].title()]+[
                f"{median(float(v[k+'_us']) for v in measurements):.2f}" for k in ('naive','warp','block','adaptive')]+
                fmt(r,'speedup warp_speedup',3))
    tab('6','中等行数的探索性补测',
        'S 表示 Softmax，R 表示 RMSNorm。选择列为两段规则的实际分工。四列时间是三遍单次中位耗时的中位数，单位为 μs。末两列为每遍先配对再取中位数的耗时比，分子均为固定 Block。此批输入用于发现问题，不参与阈值校准或最终验证。',
        ['算子','M','N','选择','朴素','Warp','Block','两段','B/两段','B/Warp'],results)

    for j,o in enumerate(ops):
        rows=[]
        for method in ['warp','block','multi']:
            for m in ms:
                rows.append([method[0].upper(),m]+[f'{cal[o,m,n,method]:.1f}' if (o,m,n,method) in cal else '—' for n in ns])
        tab(str(j+7),names[j]+' 全部校准耗时',
            '每列标题为行长 N。W、B、M 分别表示 Warp、Block 和 Multi-Block。第二列为行数。每个单元格为一次前向的中位耗时（μs），保留一位小数。横线表示直接复用 Block。每个算子覆盖 240 种形状，实际计时 592 组。拟合使用未舍入的数据。',
            ['策略','行数']+list(map(str,ns)),rows)

    for j,o in enumerate(ops):
        for page in [0,1]:
            rows=[]
            for m,n in (grid(test)[:35] if page==0 else grid(test)[35:]):
                k=o,m,n
                r=test[k]
                assert all(t['current']==r['current'] for t in triples[k])
                rows.append([m,n,r['previous'][0].upper()+' / '+r['current'][0].upper()]+
                    [f"{median(float(t[x+'_us']) for t in triples[k]):.2f}" for x in ('naive','block','original','refined')]+
                    fmt(r,'naive_ratio block_ratio original_ratio',3))
            tab(str(9+j*2+page),names[j]+f' 最终独立验证（{page+1}/2）',
                '选择列按两段 / 三段顺序给出实际内核，W 表示 Warp，B 表示 Block。时间为三遍单次中位耗时的中位数（μs）。末三列分别以朴素 CUDA、固定 Block 和两段策略为对照，分母为三段策略。比值先在同一遍内配对再取中位数，因而不能直接用表中时间相除。',
                ['M','N','选择','朴素','Block','两段','三段','朴素','Block','两段'],
                rows, [(3,'输入与选择'),(4,'连续调用耗时'),(3,'相对三段的耗时比')])
    (DOC/'GPU程序设计-实验结果附表.md').write_text('\n'.join(md)+'\n')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tables-only', action='store_true', help='Skip figures and Chinese font checks')
    args = parser.parse_args()
    tables()
    if not args.tables_only:
        plots()
    print(f'Output: {DOC}')

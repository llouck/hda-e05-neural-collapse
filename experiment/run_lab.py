# 与初始 Notebook 等价的命令行示范。提交前仍需补写 Notebook。
import matplotlib
matplotlib.use("Agg")
# 学生修改 ① 运行前先猜，猜错同样有价值。
prediction = ""
why = ""
# 学生修改 ② 第一次保留 None。第二次把 None 改为 4 或 16，写明理由。
extra = None
code='E05'
factor='训练轮数'
metric='类内与类间散度之比'
nameA,nameB='训练样本','评估样本'
fields='分类准确率,类内散度,类间散度'
default_values=[1, 8, 32]
assert extra in [None]+[4, 16], '先从给定的两个安全值中选一个'
values=sorted(default_values+([] if extra is None else [extra]))
seeds=[17,29,43]
print(factor,values,metric)

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
from sklearn.preprocessing import StandardScaler
from time import perf_counter
import sys, sklearn, scipy, matplotlib, json
from IPython.display import display
# 固定数值库线程数，避免小矩阵计算时反复创建工作线程。
limit = threadpool_limits(limits=1)
def split(n,s,ntrain):
    idx=np.random.default_rng(s).permutation(n)
    return idx[:ntrain],idx[ntrain:]
def standard(X,i,j):
    scale=StandardScaler().fit(X[i])
    return scale.transform(X[i]),scale.transform(X[j])
details=[]
def note(v,s,method,a,b,c):
    details.append([v,s,method,a,b,c])
with np.load('data.npz',allow_pickle=False) as f:
    for key in f.files:
        arr=f[key]
        if key=='X': arr=arr.astype(float)
        globals()[key]=arr
        print(key,arr.shape,'min/max:',round(arr.min(),4),round(arr.max(),4))
assert np.isfinite(X).all()

assert list(X.shape)==[600, 64]
out=Path('output')
out.mkdir(exist_ok=True)

used_demo=False
from sklearn.neural_network import MLPClassifier
def experiment(v,s):
    i,j=split(len(X),s,400)
    A=X/16.
    net=MLPClassifier(hidden_layer_sizes=(80,),activation='relu',solver='adam',
                      batch_size=50,learning_rate_init=.005,random_state=s)
    for _ in range(v): net.partial_fit(A[i],y[i],classes=np.arange(10))
    H=np.maximum(0,A@net.coefs_[0]+net.intercepts_[0])
    vals=[]
    for name,k in [('train',i),('holdout',j)]:
        centers=np.array([H[k][y[k]==g].mean(0) for g in range(10)])
        C=centers[y[k]]
        within=np.mean(np.sum((H[k]-C)**2,axis=1))
        between=np.mean(np.sum((C-H[k].mean(0))**2,axis=1))
        note(v,s,name,net.score(A[k],y[k]),within,between)
        vals.append(within/max(between,1e-12))
    return vals


a0,b0=experiment(default_values[0],17)
print('设置',default_values[0],metric)
print('A',nameA,round(float(a0),6),'  B',nameB,round(float(b0),6))
print('附表 a,b,c =',fields)
print('第一条明细',details[0])


rows=[]
details.clear()
for v in values:
    for s in seeds:
        a,b=experiment(v,s)
        rows.append([v,s,float(a),float(b)])
res=pd.DataFrame(rows,columns=['value','seed','A','B'])
detail=pd.DataFrame(details,columns=['value','seed','method','a','b','c'])
assert not res.duplicated(['value','seed']).any()
assert np.isfinite(res[['A','B']]).all().all()
assert len(res)==len(values)*len(seeds)
display(res.round(6))
summary=res.groupby('value')[['A','B']].agg(['mean','std','median'])
display(summary.round(6))
print('标准差描述不同轮次的波动，不能直接解释成置信区间。')



fig,ax=plt.subplots(figsize=(7,3.8),layout='constrained')
for k,col,mark in [('A','#106c74','o'),('B','#ca572c','s')]:
    g=res.groupby('value')[k]
    ax.plot(g.mean().index,g.mean(),marker=mark,label=k,c=col,ls='-' if k=='A' else '--')
    ax.scatter(res.value,res[k],alpha=.28,color=col,s=24)
ax.set(xlabel='Setting',ylabel='Metric',title=code+'   /   mean and individual runs')
ax.set_xticks(values,[str(x) for x in values])
if code=='E03': ax.set_yscale('log')
ax.grid(axis='y',alpha=.2)
ax.legend()
fig.savefig(out/'compare.png',dpi=160)
plt.close()
print('横轴',factor,'  纵轴',metric)
print('A =',nameA,'  B =',nameB,'。若看似只有一条线，请检查两列是否重合。')


focus=default_values[1]
one=detail[(detail.value==focus)&(detail.seed==17)]
print('分别看准确率、类内和类间散度')
display(detail.groupby(['value','method'])[['a','b','c']].mean())

# 我的额外核验。不要覆盖原始数据。
# 用一个具体数值、反例或原文位置说明自己核验了什么。

observation = ""
limit_of_claim = ""

res.to_csv(out/'results.csv',index=False,encoding='utf-8-sig')
detail.to_csv(out/'detail.csv',index=False,encoding='utf-8-sig')
summary.to_csv(out/'summary.csv',encoding='utf-8-sig')
meta=dict(code=code,factor=factor,metric=metric,A=nameA,B=nameB,abc=fields,values=values,seeds=seeds,
          prediction=prediction,why=why,observation=observation,limit_of_claim=limit_of_claim,
          python=sys.version.split()[0],numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,
          sklearn=sklearn.__version__,matplotlib=matplotlib.__version__)
(out/'protocol.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
todo=[]
if extra is None: todo.append('增加一档自选设置，保留默认档')
if not all(a.strip() for a in (prediction,why,observation,limit_of_claim)): todo.append('写全预测、依据、观察与边界')
if code.startswith('C') and used_demo: todo.append('补完 student 函数，重启并运行全部单元')
print('导出目录',out.resolve())
print('仍需处理',todo if todo else '基本字段已齐，请人工检查本题专属证据、引用及论文')

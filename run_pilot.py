"""Phase 1: clean baseline and controlled duplicate leakage. Not a deployment model."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from lightgbm import LGBMClassifier

COMPAS_URL = 'https://raw.githubusercontent.com/propublica/compas-analysis/bafff5da3f2e45eca6c2d5055faad269defd135a/compas-scores-two-years.csv'

def load_acs(task, data_dir):
    from folktables import ACSDataSource, ACSIncome, ACSEmployment
    problem = {'income': ACSIncome, 'employment': ACSEmployment}[task]
    frames = []
    for year in range(2014, 2019):
        source = ACSDataSource(survey_year=str(year), horizon='1-Year', survey='person', root_dir=str(data_dir/'acs'))
        raw = source.get_data(states=['CA', 'TX'], download=True)
        X, y, g = problem.df_to_numpy(raw)
        df = pd.DataFrame(X, columns=problem.features)
        df['y'], df['group'], df['year'] = y.astype(int), g.astype(int), year
        # Only White-alone and Black-alone records for this two-group pilot.
        df = df[df.group.isin([1,2])].drop(columns=['RAC1P'], errors='ignore')
        df['group'] = df.group.map({1:'White',2:'Black'})
        frames.append(df.sample(n=min(6000,len(df)), random_state=100+year))
    data = pd.concat(frames, ignore_index=True)
    numeric = [c for c in ['AGEP','WKHP'] if c in data]
    return data, numeric

def load_compas(data_dir):
    path = data_dir/'compas-scores-two-years.csv'
    if not path.exists():
        pd.read_csv(COMPAS_URL).to_csv(path,index=False)
    d = pd.read_csv(path)
    d = d[d.days_b_screening_arrest.between(-30,30) & (d.is_recid != -1) & (d.c_charge_degree != 'O') & (d.score_text != 'N/A') & d.score_text.notna() & d.race.isin(['African-American','Caucasian'])].copy()
    cols = ['age','priors_count','juv_fel_count','juv_misd_count','juv_other_count','sex','c_charge_degree']
    df = d[cols].copy(); df['y']=d.two_year_recid.astype(int); df['group']=d.race.map({'African-American':'Black','Caucasian':'White'})
    # Keep only pre-screening-style features; no risk scores, post-screening outcomes or IDs.
    return df.reset_index(drop=True), cols[:5]

def synthetic():
    rng=np.random.default_rng(42); n=3600
    x=rng.normal(size=(n,5)); g=rng.choice(['Black','White'],n); year=np.repeat([2016,2017,2018],1200)
    p=1/(1+np.exp(-(x[:,0]+.8*x[:,1]+.5*(g=='White')))); y=rng.binomial(1,p)
    d=pd.DataFrame(x,columns=list('abcde')); d['y']=y; d['group']=g; d['year']=year
    return d,list('abcde')

def strat(d): return d.y.astype(str)+'_'+d.group

def split(d, seed, random=False):
    if 'year' in d and not random:
        dev=d[d.year<2018]; test=d[d.year==2018]
    else:
        dev,test=train_test_split(d,test_size=.25,random_state=seed,stratify=strat(d))
    train,val=train_test_split(dev,test_size=.25,random_state=seed,stratify=strat(dev))
    assert not (set(train.index)&set(val.index) or set(train.index)&set(test.index) or set(val.index)&set(test.index))
    return train,val,test

def metrics(y,p,g):
    y,p,g=map(np.asarray,(y,p,g)); rates=[]
    for a in ['Black','White']:
        mask=g==a
        if not mask.any() or not (mask&(y==1)).any() or not (mask&(y==0)).any(): raise ValueError('Missing group/label cell')
        rates.append([p[mask].mean(),p[mask&(y==1)].mean(),p[mask&(y==0)].mean()])
    diff=np.abs(np.subtract(*rates))
    return dict(accuracy=float((y==p).mean()),dp_gap=float(diff[0]),eo_gap=float(max(diff[1:])))

def multiplicity(val_predictions,test_predictions,y_val,eps=.01):
    acc=(val_predictions==np.asarray(y_val)).mean(axis=1)
    best=int(np.argmax(acc)); eligible=acc>=acc[best]-eps-1e-12
    disagreements=test_predictions[eligible]!=test_predictions[best]
    return best,dict(ambiguity=float(disagreements.any(axis=0).mean()),discrepancy=float(disagreements.mean(axis=1).max()),eligible=int(eligible.sum()),validation_accuracy=float(acc[best]))

def fit_candidates(train,val,test,numeric,seed,repeats):
    cols=[c for c in train.columns if c not in ['y','group','year']]; cat=[c for c in cols if c not in numeric]
    rng=np.random.default_rng(seed); preds_v=[]; preds_t=[]; families=[]
    for i in range(repeats):
        boot=train.iloc[rng.integers(0,len(train),len(train))]
        for family in ['logistic','lightgbm']:
            pre=ColumnTransformer([('num',make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),numeric),('cat',make_pipeline(SimpleImputer(strategy='most_frequent'),OneHotEncoder(handle_unknown='ignore')),cat)])
            est=LogisticRegression(C=[.1,1,10][i%3],max_iter=500,random_state=seed+i) if family=='logistic' else LGBMClassifier(n_estimators=60,num_leaves=[7,15,31][i%3],verbosity=-1,n_jobs=2,random_state=seed+i)
            model=make_pipeline(pre,est); model.fit(boot[cols],boot.y)
            preds_v.append(model.predict(val[cols])); preds_t.append(model.predict(test[cols])); families.append(family)
    return np.array(preds_v),np.array(preds_t),families

def contaminate(train,test,fraction,seed):
    # Replace, rather than append, training rows to keep training size fixed.
    rng=np.random.default_rng(seed); n=round(fraction*len(test))
    if n==0: return train.copy(),0
    if n>len(train): raise ValueError('Too many duplicates requested')
    keep=rng.permutation(len(train))[n:]; copied=rng.permutation(len(test))[:n]
    return pd.concat([train.iloc[keep],test.iloc[copied]],axis=0),n

def run(d,numeric,task,seeds,repeats,eps):
    rows=[]
    for seed in seeds:
        for split_name in (['temporal','random'] if 'year' in d else ['random']):
            tr,va,te=split(d,seed,random=split_name=='random')
            for severity in [0,.05,.15,.30]:
                t,n=contaminate(tr,te,severity,seed+900)
                assert len(t)==len(tr) and len(set(t.index)&set(te.index))==n and not set(t.index)&set(va.index)
                pv,pt,families=fit_candidates(t,va,te,numeric,seed,repeats)
                best,m=multiplicity(pv,pt,va.y,eps)
                row=dict(dataset=task,split=split_name,seed=seed,severity=severity,overlap=n,train_n=len(t),validation_n=len(va),test_n=len(te),black_n=int((te.group=='Black').sum()),white_n=int((te.group=='White').sum()),candidate_n=len(families),selected_family=families[best],**metrics(te.y,pt[best],te.group),**m)
                rows.append(row); print(task,split_name,seed,severity,'accuracy',round(row['accuracy'],3),flush=True)
    out=pd.DataFrame(rows); cols=['accuracy','dp_gap','eo_gap','ambiguity','discrepancy']; base=out[out.severity==0].set_index(['dataset','split','seed'])
    for c in cols: out['delta_'+c]=out[c]-out.set_index(['dataset','split','seed']).index.map(base[c])
    return out

def main():
    p=argparse.ArgumentParser(); p.add_argument('--dataset',choices=['income','employment','compas','synthetic'],required=True); p.add_argument('--data-dir',type=Path,default=Path('data')); p.add_argument('--out',type=Path,default=Path('results')); p.add_argument('--seeds',type=int,nargs='+',default=[11,22,33]); p.add_argument('--repeats',type=int,default=6); p.add_argument('--epsilon',type=float,default=.01); a=p.parse_args()
    a.data_dir.mkdir(parents=True,exist_ok=True); a.out.mkdir(parents=True,exist_ok=True)
    if a.dataset=='synthetic': d,num=synthetic()
    elif a.dataset=='compas': d,num=load_compas(a.data_dir)
    else: d,num=load_acs(a.dataset,a.data_dir)
    assert d.index.is_unique
    out=run(d,num,a.dataset,a.seeds,a.repeats,a.epsilon); path=a.out/f'{a.dataset}_pilot.csv'; out.to_csv(path,index=False); print('Wrote',path)
if __name__=='__main__': main()

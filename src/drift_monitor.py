import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
def psi(expected, actual, bins=10):
    expected=np.asarray(expected,dtype=float); actual=np.asarray(actual,dtype=float)
    edges=np.unique(np.quantile(expected[~np.isnan(expected)], np.linspace(0,1,bins+1)))
    if len(edges)<3: return 0.0
    edges[0]=-np.inf; edges[-1]=np.inf
    e,_=np.histogram(expected[~np.isnan(expected)],bins=edges)
    a,_=np.histogram(actual[~np.isnan(actual)],bins=edges)
    ep=np.clip(e/e.sum(),1e-6,None); ap=np.clip(a/max(a.sum(),1),1e-6,None)
    return float(np.sum((ap-ep)*np.log(ap/ep)))
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--input",required=True,help="CSV containing new customer feature rows")
    args=parser.parse_args()
    ref=pd.read_csv(ROOT/"artifacts"/"reference_data.csv")
    cur=pd.read_csv(args.input)
    results={}
    for col in ref.select_dtypes(include="number").columns:
        if col in cur:
            actual=pd.to_numeric(cur[col],errors="coerce").dropna()
            if len(actual): results[col]=round(psi(ref[col].dropna(),actual),4)
    print("PSI by numeric feature:",results)
    print("Policy: <0.10 low; 0.10-0.20 investigate; >0.20 alert and review.")
if __name__=="__main__": main()

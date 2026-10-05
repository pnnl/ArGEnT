# -*- coding: utf-8 -*-
"""
Created on Sun Feb  4 23:41:42 2024

@author: chen096
"""

# %%
import os
import pandas as pd
import numpy as np
import pickle
import re
import matplotlib.pyplot as plt
from pathlib import Path
import h5py

root=str(Path(__file__).resolve().parent / "comsol")
datasetFolder=['GM']
var_names=["x","y","phie_neg","eta_neg","cR","u","v","p"]
diameter=14E-6
bound=np.array([[0,0], [1E-4, 1.2E-4]])
lenL=bound[1,0]-bound[0,0]
opInlet_x  = np.linspace(bound[0,0],bound[1,0],101)
def opInlet_fun(x, u0, A1,A2,lambda1, lambda2, phi1, phi2, **kwargs):
    u = ( u0+u0*(A1*np.sin(2*np.pi/lambda1*x + phi1)) 
         +u0*(A2*np.sin(2*np.pi/lambda2*x + phi2)) )
    return u

for folder in datasetFolder:
    print(f"Processing dataset {folder}...")
    h5out=os.path.join(root, f"{folder}.h5")
    # find all the .txt files under the folder
    folder_path = Path(os.path.join(root,folder))
    txt_files = list(folder_path.rglob("result_*.txt"))  # Recursively find 
    # parse the result files
    params_all = []
    files_all=[]
    caseID = -1
    with h5py.File(h5out, "w") as hf: 
        hf.attrs["diameter"] = diameter
        cases_grp = hf.create_group("cases")
        cases_grp.attrs["diameter"] = diameter  
        cases_grp.attrs["bound"] = bound
        cases_grp.attrs["lenL"] = lenL
        cases_grp.attrs["columns"] = np.array(var_names, dtype='S')        
        cases_grp.attrs["opInlet_x"] = opInlet_x
        for file in txt_files[:]:
            caseID += 1
            print(f"processing case{caseID}...")
            solution = pd.read_csv(file, 
                                sep='\s+',
                                skiprows=9,
                                header=None, 
                                names=var_names,)
            solution[["x","y"]] *= 1e-6
            dst = cases_grp.create_dataset(f"case{caseID:06d}", data=solution.values, compression="gzip")
            dst.attrs['caseID'] = caseID
            dst.attrs['file'] = str(Path(*file.parts[-2:]))
            opInlet_cols=[c for c in paras.keys() if c not in col_centers]
            opInlet_paras=np.array([paras[k] for k in opInlet_cols], dtype=np.float64)
            dst.attrs['opInlet_paras']=opInlet_paras
            dst.attrs['opInlet_cols']=np.array(opInlet_cols, dtype='S') 
            dst.attrs['opInlet_v'] = opInlet_fun(opInlet_x, **paras)
    print(f"Wrote {folder} cases to {h5out}")
    # show structure of the h5 file
    def print_h5(name, obj):
        indent_level = name.count('/')
        indent = '  ' * indent_level
        typename = 'Group' if isinstance(obj, h5py.Group) else 'Dataset'
        print(f"{indent}- {name.split('/')[-1]} ({typename})")        
        for key, val in obj.attrs.items():
            print(f"{indent}    -> Attr: {key} = {type(val)}")
    with h5py.File(h5out, "r") as hf:
       hf.visititems(print_h5)

print(os.getcwd())
# %%

import __main__
import os
import shutil
import numpy as np
import torch
from functools import wraps


def treeFunction(fun, **kwargs):
    @wraps(fun)
    def Func(*args):
        out=[]
        for arg in args:
            if isinstance(arg, dict):
                tmp={}
                for key in arg:
                    tmp[key]=Func(arg[key])
                out.append(tmp)
            elif isinstance( arg, (list, tuple)):
                tmp=[ Func(iarg) for iarg in arg]
                out.append(type(arg)(tmp))
            else:
                out.append(fun(arg, **kwargs) if arg is not None else None)
        return out if len(out)>1 else out[0]
    return Func

treeToNumpy = treeFunction(lambda x: x.detach().cpu().numpy()
                           if not isinstance(x,np.ndarray)
                           else x)
treeToTensor= treeFunction(lambda x:
                           torch.as_tensor(x, dtype=torch.defaultReal,
                           device=torch.defaultDevice))



def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise ValueError('Boolean value expected.')


import inspect
def record_init_params(attr_name="input_params", exclude=("self",)):
    def decorator(init_fn):
        sig = inspect.signature(init_fn)

        @wraps(init_fn)
        def wrapper(*args, **kwargs):
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            self_obj = bound.arguments.get("self")
            params = {k: v for k, v in bound.arguments.items() if k not in exclude}
            setattr(self_obj, attr_name, params)
            return init_fn(*args, **kwargs)

        return wrapper
    return decorator


if __name__ == "__main__":
    class TestClass:
        @record_init_params()
        def __init__(self, a, b=2, c=3):
            pass
        def print_params(self):
            print(self.input_params)
    test_instance = TestClass(1, c=4)
    test_instance.print_params()




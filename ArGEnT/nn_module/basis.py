from collections.abc import Sequence
from typing import List

import torch 
import torch.nn as nn
import numpy as np
from ..utils import record_init_params
ACTIVATION_DICT={
                "relu": torch.relu,
                "selu": torch.selu,
                "gelu": torch.nn.GELU(),
                "sigmoid": torch.sigmoid,
                "sin": torch.sin,
                "swish": lambda x: x*torch.sigmoid(x),
                "tanh": torch.tanh,
        }
def get_activation(activation):
    if callable(activation):
        return activation 
    elif isinstance(activation, str) and activation.lower() in ACTIVATION_DICT:
        return ACTIVATION_DICT[activation.lower()]
    else:
        raise ValueError(f"Unsupported activation function: {activation}")


class FNN(torch.nn.Module):
    @record_init_params()
    def __init__(self, 
                 layers: list[int],
                 activation: callable = torch.relu, 
                 initial_method: str = 'default'):
        '''
        Parameterss
        ----------
        layers : list
            The number of neurons for each layer        
        '''        
        super(FNN, self).__init__()
        self.Nin = layers[0]
        self.layers=layers
        
        if callable(activation):
            self.activation = activation 
        elif isinstance(activation, str) and activation.lower() in ACTIVATION_DICT:
            self.activation = ACTIVATION_DICT[activation.lower()]
        else:
            raise ValueError(f"Unsupported activation function: {activation}")
        self.net = torch.nn.ModuleList()
        for i in range(len(layers)-1):
            self.net.append(torch.nn.Linear(layers[i],layers[i+1]))
        assert initial_method.lower() in ['glorot normal', 'default'], "Not implemented initialization, please choose from 'Glorot normal' or 'default'" 
        if initial_method.lower()=='glorot normal':
            self.init_params_Glorot()
        else:
            pass
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        '''
        Forward propagation of network
        '''
        for linear in self.net[:-1]:
            x=self.activation(linear(x))
        y=self.net[-1](x)
        return y
    def init_params_Glorot(self):
        '''
        initialize network parameters useing Glorot normalization
        '''        
        initializer     = torch.nn.init.xavier_normal_ #iniFun_dict.get("Glorot normal")
        initializer_zero= torch.nn.init.zeros_ #siniFun_dict.get("zeros")
        for net in self.net:
            initializer(net.weight)
            if net.bias is not None:
                initializer_zero(net.bias)
        return

class SineLayer(nn.Module):
    def __init__(self, input_dim, output_dim, omega_0=30.0, is_first=False):
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)
        self.omega_0 = omega_0
        self.is_first = is_first
        self.reset_parameters()

    def reset_parameters(self):
        with torch.no_grad():
            if self.is_first:
                bound = 1.0 / self.linear.in_features
            else:
                bound = np.sqrt(6.0 / self.linear.in_features) / self.omega_0
            self.linear.weight.uniform_(-bound, bound)
            self.linear.bias.uniform_(-bound, bound)

    def forward(self, inputs):
        return torch.sin(self.omega_0 * self.linear(inputs))


class Siren(nn.Module):
    def __init__(
        self,layers,
        activation: callable = torch.relu, # placeholder, not used
        initial_method: str = 'default',    # placeholder, not used
        omega_0=30.0,
    ):
        super().__init__()
        linears = []
        depth = len(layers)
        for i in range(depth - 2):
            linears.append(
                SineLayer(
                    layers[i],
                    layers[i+1],
                    omega_0=omega_0,
                    is_first=True if i==0 else False,
                )
            )
        self.sine_layers = nn.Sequential(*linears)
        self.final = nn.Linear(layers[-2], layers[-1])
        with torch.no_grad():
            in_fan = layers[-2]
            bound = np.sqrt(6.0 / in_fan) / omega_0
            self.final.weight.uniform_(-bound, bound)
            self.final.bias.uniform_(-bound, bound)

    def forward(self, inputs):
        return self.final(self.sine_layers(inputs))


class MFNN(torch.nn.Module):
    """ 
    Modified Neural Networks in the paper Wang, Sifan, Yujun Teng, and Paris Perdikaris. "Understanding and mitigating gradient flow pathologies in physics-informed neural networks." SIAM Journal on Scientific Computing 43.5 (2021): A3055-A3081.
    """
    @record_init_params()
    def __init__(self, layers: list[int], 
                 activation: callable = torch.relu, 
                 initial_method: str = 'default'):
        '''
        Parameters
        ----------
        layers : list
            The number of neurons for each layer        
        '''        
        super(MFNN, self).__init__()
        self.layers=layers
        self.Nin = layers[0]
        if callable(activation):
            self.activation = activation 
        elif isinstance(activation, str) and activation.lower() in ACTIVATION_DICT:
            self.activation = ACTIVATION_DICT[activation.lower()]
        else:
            raise ValueError(f"Unsupported activation function: {activation}")
        self.Znet = torch.nn.ModuleList()
        for i in range(len(layers)-1):
            self.Znet.append(torch.nn.Linear(layers[i],layers[i+1]))
        self.Unet = torch.nn.Linear(layers[0],layers[1])
        self.Vnet = torch.nn.Linear(layers[0],layers[1])
        assert initial_method.lower() in ['glorot normal', 'default'], "Not implemented initialization, please choose from 'Glorot normal' or 'default'" 
        if initial_method.lower()=='glorot normal':
            self.init_params_Glorot()
        else:
            pass
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        '''
        Forward propagation of network
        '''
        U=self.activation(self.Unet(x))
        V=self.activation(self.Vnet(x))
        for linear in self.Znet[:-1]:
            Z=self.activation(linear(x))
            x=Z*U + (1-Z)*V
        y=self.Znet[-1](x)
        return y
    def init_params_Glorot(self):
        '''
        initialize network parameters useing Glorot normalization
        '''        
        initializer     = torch.nn.init.xavier_normal_ #iniFun_dict.get("Glorot normal")
        initializer_zero= torch.nn.init.zeros_ #siniFun_dict.get("zeros")
        for net in self.Znet+[self.Unet, self.Vnet]:
            initializer(net.weight)
            if net.bias is not None:
                initializer_zero(net.bias)
        return

class standardDeepONet(torch.nn.Module):
    @record_init_params()
    def __init__(self, 
                 dim_query: int = 2,  # channels of query points
                 dim_params: int = 101, # dimension of geometric parameters and extra operator input (e.g., initial condition)
                 dim_out: int = 1,    # channels of output
                 hiddenDim: int = 128,  # embedding dim
                 hiddenLayers: int = 2,  # number of hidden layers in branch and trunk net
                 activation:  str = 'relu', # the activation function 
                 ):
        super(standardDeepONet, self).__init__()
        self.dim_query = dim_query
        self.dim_params = dim_params
        self.dim_out = dim_out
        self.hiddenDim = hiddenDim  
        self.hiddenLayers = hiddenLayers
        self.activation = get_activation(activation)
        self.trunk_net = FNN(layers=[dim_query]+[hiddenDim]*hiddenLayers+[hiddenDim], activation=self.activation)
        self.branch_net = FNN(layers=[dim_params]+[hiddenDim]*hiddenLayers+[hiddenDim*self.dim_out], activation=self.activation)
        
    def forward(self, x_query, Paras):
        """
        x_query: tensor (B, N, dim_query), 
        Paras: tensor (B, 1, dim_params)
        out: tensor (B, N, dim_out)
        """
        trunk_out = self.trunk_net(x_query)  # (B, N, hiddenDim)
        branch_out = self.branch_net(Paras)  # (B, 1, hiddenDim*dim_out)
        out =  trunk_out@branch_out.view(-1, self.hiddenDim, self.dim_out) # (B, N, dim_out)
        return out

class modifiedDeepONet(torch.nn.Module):
    """ 
    Modified Deep Operator Networks in the paper Wang, Sifan, Hanwen Wang, and Paris Perdikaris. "Improved architectures and training algorithms for deep operator networks." Journal of Scientific Computing 92.2 (2022): 35.
    """    
    @record_init_params()
    def __init__(self, 
                 dim_query: int = 2,  # channels of query points
                 dim_params: int = 101, # dimension of geometric parameters and extra operator input (e.g., initial condition)
                 dim_out: int = 1,    # channels of output
                 hiddenDim: int = 128,  # embedding dim
                 hiddenLayers: int = 2,  # number of hidden layers in branch and trunk net
                 activation:  str = 'relu', # the activation function 
                 ):
        super(modifiedDeepONet, self).__init__()
        self.dim_query = dim_query
        self.dim_params = dim_params
        self.dim_out = dim_out
        self.hiddenDim = hiddenDim  
        self.hiddenLayers = hiddenLayers
        self.activation = get_activation(activation)
        self.Unet = torch.nn.Linear(dim_query, hiddenDim)
        self.Vnet = torch.nn.Linear(dim_params, hiddenDim)
        layers_trunk = [dim_query]+[hiddenDim]*hiddenLayers+[hiddenDim]
        layers_branch = [dim_params]+[hiddenDim]*hiddenLayers+[hiddenDim*dim_out]
        self.linears_trunk = torch.nn.ModuleList()
        self.linears_branch = torch.nn.ModuleList()
        for i in range(hiddenLayers+1):
            self.linears_trunk.append(torch.nn.Linear(layers_trunk[i], layers_trunk[i+1]))
            self.linears_branch.append(torch.nn.Linear(layers_branch[i], layers_branch[i+1]))
    def forward(self, x_query, Paras):
        """
        x_query: tensor (B, N, dim_query), 
        Paras: tensor (B, 1, dim_params)
        out: tensor (B, N, dim_out)
        """
        B, N, _ = x_query.shape
        y_trunk, y_branch = x_query, Paras
        U=  self.activation(  self.Unet(y_trunk)  )
        V=  self.activation(  self.Vnet(y_branch) )
        for linear_trunk, linear_branch in zip(self.linears_trunk[:-1],self.linears_branch[:-1]):
            Z_trunk=self.activation(linear_trunk(y_trunk))
            Z_branch=self.activation(linear_branch(y_branch))
            y_trunk  =Z_trunk*U + (1-Z_trunk)*V
            y_branch =Z_branch*U + (1-Z_branch)*V
        y_trunk=self.linears_trunk[-1](y_trunk) # (B, N, hiddenDim)
        y_branch=self.linears_branch[-1](y_branch) # (B, N, hiddenDim*dim_out)
        
        y_trunk =y_trunk.reshape(B, N, 1, self.hiddenDim)
        y_branch=y_branch.reshape(B, N, self.dim_out, self.hiddenDim)
        y =(y_trunk*y_branch).sum(dim=-1) # (B, N, dim_out)
        return y

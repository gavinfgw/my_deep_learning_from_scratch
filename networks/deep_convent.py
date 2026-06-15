import sys,os
sys.path.append(os.pardir)
import numpy as np
import pickle
from collections import OrderedDict
from common.layers import *


class DeepConvNet:
    """
    深层高精度ConvNet
    
    网络结构如下所示：
        conv - relu - conv- relu - pool -
        conv - relu - conv- relu - pool -
        conv - relu - conv- relu - pool -
        affine - relu - dropout - affine - dropout - softmax
    """
    def __init__(self,input_dim=(1,28,28),
                conv_param_1 = {'filter_num':16, 'filter_size':3, 'pad':1, 'stride':1},
                conv_param_2 = {'filter_num':16, 'filter_size':3, 'pad':1, 'stride':1},
                conv_param_3 = {'filter_num':32, 'filter_size':3, 'pad':1, 'stride':1},
                conv_param_4 = {'filter_num':32, 'filter_size':3, 'pad':2, 'stride':1},
                conv_param_5 = {'filter_num':64, 'filter_size':3, 'pad':1, 'stride':1},
                conv_param_6 = {'filter_num':64, 'filter_size':3, 'pad':1, 'stride':1},
                hidden_size=50, output_size=10):
        #初始化权重
        pre_node_num = np.array([1*3*3,16*3*3,16*3*3,32*3*3,32*3*3,64*3*3,64*3*3,hidden_size])
        #为了进行科学的权重初始化,为了防止网络在训练时发生“梯度消失”或“梯度爆炸”，必须使用 He 初始化（也叫 Kaiming 初始化）
        wight_init_scales = np.sqrt(2.0/pre_node_num) # 使用ReLU的情况下推荐的初始值

        self.params = {}
        pre_channel_num = input_dim[0]
        #跟踪前一层的输出通道数（即当前层的输入通道数），初始值为 `input_dim[0]`（MNIST 中为 1，即灰度图的单通道）
        for idx,conv_param in enumerate([conv_param_1,conv_param_2,conv_param_3,conv_param_4,conv_param_5,conv_param_6]):
            self.params['W' + str(idx+1)] = wight_init_scales[idx] * np.random.randn(conv_param['filter_num'],pre_channel_num,conv_param['filter_size'],conv_param['filter_size'])
            self.params['b' + str(idx+1)] = np.zeros(conv_param['filter_num'])
            pre_channel_num = conv_param['filter_num']
        self.params['W7'] = wight_init_scales[6] * np.random.randn(64*4*4, hidden_size)
        self.params['b7'] = np.zeros(hidden_size)
        self.params['W8'] = wight_init_scales[7] * np.random.randn(hidden_size,output_size)
        self.params['b8'] = np.zeros(output_size)

        self.layers = []
        self.layers.append(Convolution(self.params['W1'],self.params['b1'],
                            conv_param_1['stride'],conv_param_1['pad']))
        self.layers.append(Relu())
        self.layers.append(Convolution(self.params['W2'], self.params['b2'], 
                           conv_param_2['stride'], conv_param_2['pad']))
        self.layers.append(Relu())
        self.layers.append(Pooling(pool_h=2, pool_w=2, stride=2))
        self.layers.append(Convolution(self.params['W3'], self.params['b3'], 
                           conv_param_3['stride'], conv_param_3['pad']))
        self.layers.append(Relu())
        self.layers.append(Convolution(self.params['W4'], self.params['b4'],
                           conv_param_4['stride'], conv_param_4['pad']))
        self.layers.append(Relu())
        self.layers.append(Pooling(pool_h=2, pool_w=2, stride=2))
        self.layers.append(Convolution(self.params['W5'], self.params['b5'],
                           conv_param_5['stride'], conv_param_5['pad']))
        self.layers.append(Relu())
        self.layers.append(Convolution(self.params['W6'], self.params['b6'],
                           conv_param_6['stride'], conv_param_6['pad']))
        self.layers.append(Relu())
        self.layers.append(Pooling(pool_h=2, pool_w=2, stride=2))
        self.layers.append(Affine(self.params['W7'], self.params['b7']))
        self.layers.append(Relu())
        self.layers.append(Dropout(0.5))
        self.layers.append(Affine(self.params['W8'], self.params['b8']))
        self.layers.append(Dropout(0.5))
        
        self.last_layer = SoftmaxWithLoss()

    
    def predict(self,x,train_flg=False):
        for layer in self.layers:
            if isinstance(layer,Dropout):
                x = layer.forward(x,train_flg)
            else:
                x = layer.forward(x)
        return x 
    
    def loss(self,x,t):
        y = self.predict(x,train_flg=True)
        return self.last_layer.forward(y,t)
    
    def accuracy(self,x,t, batch_size=100):
        if t.ndim !=1:t = np.argmax(t,axis=1)
        '''
        格式	                示例	                        ndim
        类别索引            [3, 0, 7, 2]	                      1
        one-hot 编码	[[0,0,0,1,0,0,0,0,0,0], [1,0,0,...]]	 2
        '''
        acc = 0.0

        for i in range(int(x.shape[0]/batch_size)):
            #切片取出当前批次
            tx = x[i*batch_size:(i+1)*batch_size]#当前批次的输入
            tt = t[i*batch_size:(i+1)*batch_size]#当前批次的标签
            '''
            以 i=0, batch_size=100 为例：
            tx = x[0:100]    → 第0~99个样本的输入
            tt = t[0:100]    → 第0~99个样本的标签
            '''
            y = self.predict(tx,train_flg=False)
            '''
            将当前批次输入模型，得到预测结果。`train_flg=False` 表示推理模式(Dropout 不启用).
            输出 `y` 的形状为 `(batch_size, 10)`，每个样本有 10 个概率值。
            y = [[0.01, 0.02, 0.03, 0.85, 0.01, 0.01, 0.02, 0.02, 0.01, 0.02],   ← 预测为类别3
                 [0.90, 0.02, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01],   ← 预测为类别0
                ...]
            '''
            y = np.argmax(y,axis=1)#对每个样本取概率最大的类别索引：
            '''
            y = [[0.01, 0.02, 0.03, 0.85, ...],   argmax → 3
                 [0.90, 0.02, 0.01, 0.01, ...],   argmax → 0
                ...]
            结果: y = [3, 0, ...]    形状变为 (batch_size,)
            '''
            acc += np.sum(y==tt)#`y == tt` 产生布尔数组，`np.sum` 将 True 计为 1，False 计为 0：
            '''
            y  = [3, 0, 7, 2, 5]
            tt = [3, 1, 7, 2, 4]

            y == tt = [True, False, True, True, False]
            np.sum  = 3    ← 这个批次有3个预测正确
            '''

        return acc/x.shape[0]
        '''
        总正确数 / 总样本数 = 准确率

        例如:acc = 9500, x.shape[0] = 10000
        准确率 = 9500 / 10000 = 0.95 = 95%
        '''

    def gradient(self,x,t):
        #forward
        self.loss(x,t)

        #backward
        dout = 1
        dout = self.last_layer.backward(dout)

        tmp_layers = self.layers.copy()
        tmp_layers.reverse()
        for layer in tmp_layers:
            dout = layer.backward(dout)

        grads ={}
        for i,layer_idx in enumerate((0,2,5,7,10,12,15,18)):
            grads['W' + str(i+1)] = self.layers[layer_idx].dW
            grads['b' + str(i+1)] = self.layers[layer_idx].db

        return grads
    
    def save_params(self,file_name="params.pkl"):
        params = {}
        for key,val in self.params.items():
            params[key] = val
        with open(file_name, 'wb') as f:
            pickle.dump(params,f)
            
    def load_params(self,file_name='params.pkl'):
        with open(file_name,'rb') as f:
            params = pickle.load(f)
        for key, val in params.items():
            self.params[key] = val
            
        for i,layer_idx in enumerate((0,2,5,7,10,12,15,18)):
            self.layers[layer_idx].W = self.params['W' + str(i+1)]
            self.layers[layer_idx].b = self.params['b' + str(i+1)]
            
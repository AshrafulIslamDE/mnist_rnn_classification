import torch
import torch.nn as nn

class SimpleRNN(nn.Module):
    def __init__(self, input_size=28, hidden_size=64, num_classes=10):
        super(SimpleRNN, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.h_t_size=hidden_size
        # weight parameter
        self.w_xh = nn.Parameter(torch.randn(input_size, hidden_size)*0.01 )
        self.w_hh = nn.Parameter(torch.randn(self.h_t_size, hidden_size)*0.01)
        self.w_hy = nn.Parameter(torch.randn(hidden_size, num_classes)*0.01)

        self.b_h= nn.Parameter(torch.zeros(hidden_size))
        self.b_y=nn.Parameter(torch.zeros(self.num_classes))


    def forward(self,inputs):
        # inputs=(batch_size,sequence_lens,inputs_size)
        batch_size = inputs.size(0)
        h_t=torch.zeros(batch_size,self.h_t_size,device=inputs.device)

        for t in range(inputs.size(1)):
            x_t=inputs[:,t,:]
            x_w_xh= torch.matmul(x_t, self.w_xh)
            h_t_w_hh=torch.matmul(h_t, self.w_hh)
            h_t=torch.tanh(h_t_w_hh+x_w_xh+self.b_h)
        prediction = torch.matmul(h_t, self.w_hy)+self.b_y
        return prediction

class BuiltINRnn(nn.Module):
        def __init__(self, input_size=28, hidden_size=64, num_classes=10):
            super(BuiltINRnn, self).__init__()
            self.rnn = nn.RNN(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=1,
                batch_first=True,
                nonlinearity="tanh"
            )
            self.fc = nn.Linear(hidden_size, num_classes)

        def forward(self, inputs):
            batch_size = inputs.size(0)
            h_0 = torch.zeros(self.rnn.num_layers, batch_size, self.rnn.hidden_size, device=inputs.device)
            out,h_t=self.rnn(inputs, h_0)
            pred=self.fc(out[:,-1,:])
            return pred

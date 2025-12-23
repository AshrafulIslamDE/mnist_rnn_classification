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
        self.w_xh = nn.Parameter(torch.randn(input_size, hidden_size) )
        self.w_hh = nn.Parameter(torch.randn(self.h_t_size, hidden_size))
        self.w_hy = nn.Parameter(torch.randn(hidden_size, num_classes))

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

from torch.utils.data import DataLoader

from data_processing import train_data, test_data

batch_size = 512
train_data_loader=DataLoader(dataset=train_data,batch_size=batch_size,shuffle=True)
test_data_loader=DataLoader(dataset=test_data,batch_size=batch_size)

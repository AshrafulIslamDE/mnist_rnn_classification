import torch
from data_loader import train_data_loader, test_data_loader
from model_architecture import SimpleRNN, BuiltINRnn
torch.backends.cudnn.enabled = False
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)
#model = SimpleRNN().to(device)
model = BuiltINRnn().to(device)
criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

def train(dataloader):
    model.train()
    total_loss = 0
    for images,labels in dataloader:
        images = images.squeeze(1).to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        predict = model(images)
        loss=criterion(predict,labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss/len(dataloader)

def evaluate(dataloader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.squeeze(1).to(device)
            labels = labels.to(device)
            outputs = model(images)
            prediction = outputs.argmax(dim=1)
            correct += prediction.eq(labels).sum().item()
            total += labels.size(0)
    return correct/total

def train_model(epochs):
    for epoch in range(epochs):
        loss = train(train_data_loader)
        accuracy = evaluate(test_data_loader)
        print(f"Epoch {epoch + 1}: Loss={loss:.4f}, Accuracy={accuracy*100:.2f}%")


if __name__ == "__main__":
   train_model(epochs=200)
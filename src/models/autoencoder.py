import numpy as np 
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

def extract_x_train_normal(x_train, y_train):
    x_train_normal = x_train[y_train==0]
    return x_train_normal

def create_tensor(x_train_normal):
    tensor = torch.from_numpy(x_train_normal).float()
    return tensor

def create_training_batch(tensor, batch_Size):
    dataset = torch.utils.data.TensorDataset(tensor)
    batchs = torch.utils.data.DataLoader(dataset, batch_size=batch_Size, shuffle=True)
    return dataset, batchs

class Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(30, 16), nn.ReLU(), nn.Linear(16, 8), nn.ReLU())
        self.decoder = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 30))
    
    def forward(self, x):
        x = self.encoder(x)
        return self.decoder(x)

def model_training(batchs, dataset, epoch):
    loss_fn = nn.MSELoss()
    model = Model()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    epochs = epoch
    loss_history = []

    for epoch in range(epochs):
        total_loss = 0
        for (batch,) in batchs:
            optimizer.zero_grad()
            output = model(batch)
            loss = loss_fn(output, batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()*batch.shape[0]
        avg_loss = total_loss/len(dataset)
        loss_history.append(avg_loss)
    return model, loss_history

def training_x(x_val, model):
    x_val_tensor = create_tensor(x_val)
    model.eval()
    with torch.no_grad():
        result = model(x_val_tensor)
    return x_val_tensor, result

def reconstruction_errors_value(result, x_val_tensor):
    loss_v = nn.MSELoss(reduction='none')
    loss_val = loss_v(result, x_val_tensor)
    reconstruction_errors = loss_val.mean(dim=1)
    return reconstruction_errors

def seperate_errors_values(y_val, reconstruction_errors):
    reconstruction_errors_normal = reconstruction_errors[y_val.to_numpy()==0]
    reconstruction_errors_fraude = reconstruction_errors[y_val.to_numpy()==1]
    return reconstruction_errors_normal, reconstruction_errors_fraude


def threshold_calcul(percentile, reconstruction_errors_normal, reconstruction_errors):
    threshold = np.percentile(reconstruction_errors_normal, percentile)
    return threshold

def y_prediction(threshold, reconstruction_errors):
    y_predicted = np.where(reconstruction_errors < threshold, 0, 1)
    return y_predicted
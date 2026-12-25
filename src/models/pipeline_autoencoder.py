import sys
sys.path.append('../src')
from models.autoencoder import extract_x_train_normal
from models.autoencoder import create_tensor
from models.autoencoder import create_training_batch
from models.autoencoder import Model
from models.autoencoder import model_training
from models.autoencoder import training_x
from models.autoencoder import reconstruction_errors_value
from models.autoencoder import seperate_errors_values
from models.autoencoder import threshold_calcul
from models.autoencoder import y_prediction


class Autoencoder_Pipeline():
    def __init__(self, epoch_size, batch_size, learning_rate):
        self.epoch_size=epoch_size
        self.batch_size=batch_size
        self.learning_rate=learning_rate
        self.model=None
        self.threshold=None
        self.loss_history=None

    def fit(self, x_train, y_train):
        x_train_normal = extract_x_train_normal(x_train, y_train)
        tensor = create_tensor(x_train_normal)
        dataset, batchs = create_training_batch(tensor, self.batch_size)
        
        self.model, self.loss_history = model_training(batchs, dataset, self.epoch_size)
        return self.model, self.loss_history
    
    def calibrate_threshold(self, x_val, y_val, percentile):
        x_val_tensor, result = training_x(x_val, self.model)
        reconstruction_errors = reconstruction_errors_value(result, x_val_tensor)
        reconstruction_errors_normal, reconstruction_errors_fraude = seperate_errors_values(y_val, reconstruction_errors)
        self.threshold = threshold_calcul(percentile, reconstruction_errors_normal, reconstruction_errors)
        return reconstruction_errors_normal, reconstruction_errors_fraude, self.threshold


    def predicted(self, x_test):
        x_test_tensor, result = training_x(x_test, self.model)
        reconstruction_errors = reconstruction_errors_value(result, x_test_tensor)
        y_test_predicted = y_prediction(self.threshold, reconstruction_errors)
        return y_test_predicted
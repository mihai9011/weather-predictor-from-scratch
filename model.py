import numpy as np
import json
from process_dataset import *

class Layer:
    def __init__(self, ant_neurons:int, curr_neurons:int):
        self.Z = None
        self.A = None
        
        #.randn returns a np array of dimensions(ant , curr) with values out of a standardized normal distribution
        #He initialization, preventing overflow
        self.W = np.random.randn(ant_neurons, curr_neurons) * np.sqrt(2.0 / ant_neurons)
        self.b = np.zeros((curr_neurons,))

        self.dW = np.zeros((ant_neurons, curr_neurons))
        self.dZ = None
        self.db = np.zeros((curr_neurons,))



#gets the last 20% of the dataset
class WeatherGetter:
    def __init__(self, ifilename:str = "romania_weather.csv", ofilename:str = "normalized_dataset.csv", sliding_window_size:int = 14, batch_size:int = 64):
        self.data = None

        self.ofilename = ofilename
        self.ifilename = ifilename


        self.means = []
        self.stds = [] #standard deviations

        self.start = 0 #beginning of new batch in data

        self.window_size = sliding_window_size
        self.batch_size = batch_size   

        self.create_normalized_dataset()

    def has_next(self):
        return self.start + self.batch_size + self.window_size <= self.data.shape[0]

    def get_normalized_dataset(self):
        with open(self.ofilename, "r") as f:
            for line in f:
                line = line.strip()

              
                if line.startswith("# MEANS:"):
                    list_str = line.split("# MEANS:")[1].strip()
                    means = json.loads(list_str)  #parses directly

                elif line.startswith("# STDS:"):
                    list_str = line.split("# STDS:")[1].strip()
                    stds = json.loads(list_str)

        # converting to numpy arr
        self.means = np.array(means)
        self.stds = np.array(stds)

        # 20% of the dataset
        full_data = np.loadtxt(self.ofilename, delimiter=",")
        limit = int(0.8 * full_data.shape[0])

        self.data = full_data[limit:]
    
    def parse_batch(self):
        x = []
        y = []
        
        if(not self.has_next()):
            return None, None

        for i in range(self.batch_size):
            idx = self.start + i

            input_window = self.data[idx :idx + self.window_size]
            #de la 2D la 1D
            x.append(input_window.flatten())

            target = self.data[idx + self.window_size, 1:4]
            y.append(target)

        self.start += self.batch_size

        #A0 and Y
        return np.array(x), np.array(y)
    
    def reset(self):
        self.start = 0

    def create_normalized_dataset(self, ifilename:str = "romania_weather.csv", ofilename:str = "normalized_dataset.csv"):
        process_data(ifilename, ofilename)
        self.get_normalized_dataset()

    
         

class WeatherPredictor:
    def __init__(self, ifilename:str = "romania_weather.csv", ofilename:str = "normalized_dataset.csv", sliding_windows_size:int = 14, batch_size:int = 64):

        self.getter = WeatherGetter(ifilename, ofilename, sliding_windows_size, batch_size)
        self.A0, self.Y = self.getter.parse_batch()

        self.batch_size = batch_size
        self.layers = self.create_layers()

        self.load_model()

    
    def create_layers(self) -> list[Layer]:
        layer1 = Layer(224, 64)
        layer2 = Layer(64, 32)
        layer3 = Layer(32, 3)

        return [layer1, layer2, layer3]

    def leaky_relu(self, Z: np.ndarray) -> np.ndarray:
        return np.maximum(0.01* Z, Z)

    def forwardprop(self) -> None:
        self.layers[0].Z = np.dot(self.A0, self.layers[0].W) + self.layers[0].b
        self.layers[0].A = self.leaky_relu(self.layers[0].Z)

        self.layers[1].Z = np.dot(self.layers[0].A, self.layers[1].W) + self.layers[1].b
        self.layers[1].A = self.leaky_relu(self.layers[1].Z)

        self.layers[2].Z = np.dot(self.layers[1].A, self.layers[2].W) + self.layers[2].b
        self.layers[2].A = self.layers[2].Z

    #gets params from "model_params.npz", optained after 12.004 epochs of training, with a 0.0046 final mse
    def load_model(self, filename: str = "model_params.npz") -> None:
        data = np.load(filename)
        for i, layer in enumerate(self.layers):
            layer.W = data[f'W{i}']
            layer.b = data[f'b{i}']

    def __denormalize_el(self, el: np.float64, index: int) -> np.float64:
        el = el* self.getter.stds[index] +  self.getter.means[index]
        return el


    def denormalize_predictions(self):

        #without the stds and means of PRCP
        predictions = self.layers[-1].A * self.getter.stds[1:] + self.getter.means[1:]

        actuals = self.Y * self.getter.stds[1:] + self.getter.means[1:]
 
        #:.2f two decimal nums, :.1f one decimal
        for i,pred in enumerate(predictions):
            day_numb = i + 15
            row_numb = i + 14
            
            print(f'Prediction for day {day_numb}: TAVG= {pred[0]:.2f}, TMAX= {pred[1]:.2f}, TMIN= {pred[2]:.2f}')
            print(f'Actual stats: TAVG= {actuals[i, 0]:.1f}, TMAX= {actuals[i, 1]:.1f}, TMIN= {actuals[i, 2]:.1f}\n')

        
        self.A0, self.Y = self.getter.parse_batch()

        if(self.layers[-1].A is None or self.Y is None):
            print("You tested every batch out of the testing dataset!")
            return
    




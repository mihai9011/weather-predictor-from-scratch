from model import *
import random
import json


np.random.seed(0)

class Getter(WeatherGetter):
    def __init__(self, ifilename:str = "romania_weather.csv",ofilename:str = "normalized_dataset.csv", sliding_window_size:int = 14, batch_size:int = 64):
        super().__init__(ifilename, ofilename, sliding_window_size, batch_size) 

    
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

        # 80% of the dataset 
        full_data = np.loadtxt(self.ofilename, delimiter=",")
        limit = int(0.8 * full_data.shape[0])

        self.data = full_data[:limit]


class TrainableNeuralNetwork(WeatherPredictor):

    def __init__(self, ifilename:str =  "romania_weather.csv", ofilename:str = "normalized_dataset.csv", learning_rate:float = 0.013, batch_size:int = 64, sliding_window_size:int = 14):
        self.alpha = learning_rate
        self.curr_training_cycle = 0
        
        self.getter = Getter(ifilename, ofilename, sliding_window_size, batch_size)
        self.A0, self.Y = self.getter.parse_batch()

        self.batch_size = batch_size
        self.layers = self.create_layers()
        
    
    def __backprop(self) ->None:
        num_layers = len(self.layers)

        #last element in list 
        output_layer = self.layers[-1]
        prev_activation = self.layers[-2].A if num_layers > 1 else self.A0
        
        output_layer.dZ = (2 / self.batch_size) * (output_layer.A - self.Y)
        output_layer.dW = np.dot(prev_activation.T, output_layer.dZ)
        output_layer.db = np.sum(output_layer.dZ, axis=0)

        for l in reversed(range(num_layers - 1)):
            curr_layer = self.layers[l]
            next_layer = self.layers[l + 1]
            
            #prev activation, or A0
            prev_activation = self.layers[l - 1].A if l > 0 else self.A0

            dZ_next_propagated = np.dot(next_layer.dZ, next_layer.W.T)

            #catered to leaky relu
            relu_derivative = np.where(curr_layer.Z > 0, 1.0, 0.01)
            
            #Hadamard product
            curr_layer.dZ = dZ_next_propagated * relu_derivative

            curr_layer.dW = np.dot(prev_activation.T, curr_layer.dZ)
            curr_layer.db = np.sum(curr_layer.dZ, axis=0)

    def __update_params(self) -> None:
        for layer in self.layers:
            layer.W -= self.alpha * layer.dW
            layer.b -= self.alpha * layer.db

    #mean squared error
    def __mse(self) -> float:
        diff = self.layers[-1].A - self.Y
        diff = np.square(diff)

        num_outputs = self.Y.shape[1]

        return np.sum(diff)*(1/(num_outputs*self.batch_size))

    
    def train(self, max_epochs:int) -> None:
        #our normalized training dataset(70%training + 10% for validation purposes) contains 91 possible batches , so one cycle should contain 
        #one iteration through all batches

        #initializing best mse with a value resembeling infinity
        best_mse = float('inf')

        #p stands for patience and represents the number of epochs we can wait for a smaller mse value
        p = 30

    
        for epoch in range(max_epochs):

            # batches for training set
            for batch in range(81):
           
                self.forwardprop()
                self.__backprop()
                self.__update_params()
                
                self.A0, self.Y = self.getter.parse_batch()

            #remaining 10 for validation

            val_mse_sum = 0
            for batch in range(10):

                self.forwardprop()
                val_mse_sum += self.__mse()
                self.A0, self.Y = self.getter.parse_batch()
            
            avg_mse = val_mse_sum / 10

            if avg_mse < best_mse:
                best_mse = avg_mse
                p = 30
                self.__save_model()
            else:
                p -= 1

            if p == 0:
                print("Number of epochs until a smaller Mean Squared Error is found exceeded:Training process terminated!")
                break            
            
            self.curr_training_cycle +=1

            print(f'Cycle: {self.curr_training_cycle}, Error: {avg_mse:.6f}\n')
            
            self.getter.reset()
            self.A0, self.Y = self.getter.parse_batch()
            
                

    def __save_model(self, filename: str = "model_params.npz") -> None:
        params = {}
        for i, layer in enumerate(self.layers):
            params[f'W{i}'] = layer.W
            params[f'b{i}'] = layer.b
        
        # unpackagind the dict using **
        np.savez_compressed(filename, **params)

                   
 
                
Weather predicting neural network



PURPOSE OF THIS PROJECT

- by choosing a very documented, yet highly unstable and volatile event, we can test the limits of a standard feedforward neural network on a time-series regression task.

- weather fluctuations are inevitable an the climate is one of the most documented phenomena in the world,that`s why I find it 
 appropriate to center my project around it.



DATASET

- dataset is from NOAA.gov

- the dataset contains the PRCP levels, average, maximum and smallest temperature measured by 29 different meteorological stations,in different regions of Romania.

- data is measured from 27.06.2006 to 07.07.2026, to keep the climate variations recent.

- every dataset with this format can be used, but retraining the model is necessary.

- by grouping the dataset into three types, we can reach the mathematical limits of the model(avoinding overfitting, prioritizing generalization):
    - 70% of the processed dataset : training dataset
    - 10% of the processed dataset : validation dataset
    - 20% of the processed dataset : testing dataset



PROCESSED DATASET

- we use the Z-score normalization,keeping track of the medians and the standard deviations

- we average out each day from the 29 seperate entries of the meteorological stations



THE NEURAL NETWORKS ARCHITECTURE

- this neural network adopts the "sliding window method", getting as input(per row) data for 14 consecutive days and trying to
 predict data in the 15th day.

- in one forwardpropagation cycle, the model uses 64 of these so-called windows, meaning batch_size = 64. 

- each one of the 14 entries per row consists of:

        PRCP, TAVG, TMAX, TMIN, month one hot encoded

    PRCP-precipitations, measured in l/m^2
    TAVG- average temp
    TMAX- biggest temp
    TMIN- smallest temp
    month OHE- a array of 12 integers, all 0, except one, the non-zero elements index being the month

- it features 3 total layer, one of them being hidden, the layers are structured as follows:

first layer: input layer
    - A^[0] size of matrix: 64 lines by 224 columns (224 being 14 days multiplied by 16 features of a entry)

second layer: hidden layer
    - A^[1] size of matrix: 224 lines by 32 columns, containing 32 neurons with 224 parameters

third layer: output layer
    - A^[2] size of matrix: 64 lines by 3 columns, having 3 fields directly mapping to the predicted TAVG, TMAX and TMIN 

    - the mapping of the predictions to the entries in the input layer:

            first line -> predictions for 14 + 1 th day
            second line -> predictions for 14 + 2 th day
            ...
            64th line -> predictions for 14 + 64 th day



HOW TO TEST IT YOURSELF

 - create and activate a virtual environmnent and install the packages listed in the .requirements.txt file 

 - run main.py

 - the dataset will be processed at runtime

 - the predictions, calculated by the network, and the real data will be visible in the terminal 

 - you can test another batch of the testing dataset by repeating these 2 function calls:
  
    nn.forwardprop()
    nn.denormalize_predictions()

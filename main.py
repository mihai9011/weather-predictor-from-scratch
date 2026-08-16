from model import WeatherPredictor

#gets information from romania_weather.csv, generates normalized dataset in a file, named normalized_dataset.csv  by default
nn = WeatherPredictor()

nn.forwardprop()
nn.denormalize_predictions()
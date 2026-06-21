import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat

battery = pd.read_csv("metadata.csv")
print(battery.columns)
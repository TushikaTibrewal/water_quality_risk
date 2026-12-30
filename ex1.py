import seaborn as sns
from matplotlib import pyplot as plt
import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "water_potability.csv")

df = pd.read_csv(CSV_PATH)
sns.barplot(data=df,x="Potability",y="ph")
plt.title("Potability vs pH")
plt.show()
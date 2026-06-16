
import matplotlib.pyplot as plt

def plot_risk(y_prob):
    plt.plot(y_prob[:200])
    plt.title("Risk Prediction")
    plt.show()

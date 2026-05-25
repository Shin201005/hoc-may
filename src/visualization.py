import matplotlib.pyplot as plt

def plot_prediction(result_df):

    fig, ax = plt.subplots()

    ax.plot(
        result_df["Gia that"].values,
        label="Gia that"
    )

    ax.plot(
        result_df["Gia du doan"].values,
        label="Gia du doan"
    )

    ax.set_xlabel("Mau test")

    ax.set_ylabel("Gia")

    ax.legend()

    return fig
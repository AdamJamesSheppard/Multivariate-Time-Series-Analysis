"""Generate an explicit synthetic rolling one-step evaluation illustration."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from evaluate_forecast import prepare, evaluate
def main():
    rng=np.random.default_rng(42)
    t=np.arange(240); idx=pd.date_range("2020-01-01",periods=len(t),freq="h")
    y=pd.Series(2+np.sin(t/12)+.15*rng.normal(size=len(t)),index=idx)
    cut=idx[180]
    report,model=evaluate(y,cut,lags=12)
    _,xt,_,yt,_=prepare(y,cut,lags=12)
    pred=model.predict(xt)
    fig,axs=plt.subplots(2,1,figsize=(9,6),layout="constrained")
    axs[0].plot(y,label="Synthetic observations");axs[0].axvline(cut,color="k",ls="--",label="Train/test boundary")
    axs[0].legend();axs[0].set(ylabel="Illustrative units",title="Chronological split")
    axs[1].plot(yt,label="Observed test targets")
    axs[1].plot(yt.index,pred,label="Ridge one-step")
    axs[1].plot(yt.index,xt["lag_1"],label="Persistence",alpha=.65)
    axs[1].legend();axs[1].set(ylabel="Illustrative units",title="Same target timestamps and observed histories")
    for ax, locator in zip(axs,(mdates.DayLocator(interval=2),mdates.HourLocator(interval=12))):
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    fig.savefig("baseline_example.svg");plt.close(fig)
    print(report["model"],report["persistence"])
if __name__=="__main__":main()

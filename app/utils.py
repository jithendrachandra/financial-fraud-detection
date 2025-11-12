import numpy as np

def f1_score(y_true, y_pred):
    tp = np.sum((y_true==1) & (y_pred==1))
    fp = np.sum((y_true==0) & (y_pred==1))
    fn = np.sum((y_true==1) & (y_pred==0))
    if tp == 0:
        return 0.0
    return 2*tp/(2*tp+fp+fn)

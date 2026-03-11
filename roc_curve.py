#!/usr/bin/env python3
"""ROC curve & AUC computation — zero deps."""

def roc_curve(y_true, y_scores):
    pairs=sorted(zip(y_scores, y_true), reverse=True)
    P=sum(y_true); N=len(y_true)-P
    tp=fp=0; points=[(0,0)]
    for score, label in pairs:
        if label==1: tp+=1
        else: fp+=1
        points.append((fp/N if N else 0, tp/P if P else 0))
    return points

def auc(points):
    a=0
    for i in range(1,len(points)):
        a+=(points[i][0]-points[i-1][0])*(points[i][1]+points[i-1][1])/2
    return a

def test():
    yt=[1,1,0,1,0,0,1,0]; ys=[0.9,0.8,0.7,0.6,0.4,0.3,0.2,0.1]
    pts=roc_curve(yt,ys)
    a=auc(pts)
    assert 0.5<a<=1.0, f"AUC should be >0.5 for decent classifier: {a}"
    # Perfect classifier
    pts2=roc_curve([1,1,0,0],[1.0,0.9,0.1,0.0])
    assert abs(auc(pts2)-1.0)<1e-10
    # Random
    pts3=roc_curve([1,0,1,0],[0.5,0.5,0.5,0.5])
    print(f"AUC: {a:.4f}"); print("All tests passed!")
if __name__=="__main__": test()

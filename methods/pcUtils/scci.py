import numpy as np
import rpy2.robjects.numpy2ri

from rpy2 import robjects;
from rpy2.robjects import r
from rpy2.robjects.packages import importr

rpy2.robjects.numpy2ri.activate()
scci = importr('SCCI');

def SSCI(X,Y,Z=None):
    rX=r.matrix(X,ncol=1,byrow=False);
    rY=r.matrix(Y,ncol=1,byrow=False);

    if Z is not None and Z.shape[0]>0 and Z.shape[1]>0:
        row,col=Z.shape;
        rZ=r.matrix(Z,nrow=col,byrow=False); #seems like we need a transposed list of vectors for R. So nrow is actually number of columns
    else:
        row = X.shape[0]
        col = 0
        rZ  = r.matrix(nrow = row, ncol = col)
    

    
    # SCCI Description From DOCS
    # Calculates whether two random variables X and Y are independent given a set of variables Z using SCCI. 
    # A score of 0 denotes that independence holds and values greater than 0 mean that X is not independent of Y given Z. 
    # The output of SCCI(..) is the difference in number of bits between condtioning X only on Z and conditioning on Z and Y . 
    bit_diff = scci.SCCI(rX,rY,rZ)
    
    #make it mimic a pvalue
    if bit_diff<10: 
        #print("Found independence")
        #causallearn checks if pvalue (0.5) > alpha (usually 0.05), if so, it will deem the pair as independent (??? :S)
        return 0.5

    #not independent means pvalue < alpha for causal learn (0.01 < 0.05)
    #print("DEPENDENT")
    return 0
    
    

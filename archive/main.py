
import pandas as pd

# Visualization using pydot
from causallearn.utils.GraphUtils import GraphUtils
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import io

from utils import *
from methods.grasp import GRASPX
from methods.ges import GESX
from methods.pc import PCX
from methods.globe import GLOBEX
from methods.topic import TOPICX

from CausalDiscovery import CausalDiscovery


def main():
    # default parameters
    dirpath ="./"
    fname = "data.tsv"
    
    #load data
    X = pd.read_csv(dirpath+fname, sep='\t',dtype=object)
    headers = X.columns.to_list()
    data = X.to_numpy()
    
    #clean up
    dt = non_int_to_disc(data.copy(),[i for i in range(data.shape[1])] ,0)  #take non integer discrete columns and replace those values with integer indexes
    n,d =dt.shape
    

    #define arguments for methods
    ges_bic_args  = {'score_func':"local_score_BIC"}
    ges_bdeu_args = {'score_func':"local_score_BDeu"}
    ges_gen_args  = {'score_func':"local_score_CV_general"}

    pc_args_kci   = {'alpha':0.05 , 'indep_test':'kci', 'kernelZ':'Polynomial'}
    pc_args_csq   = {'alpha':0.05 , 'indep_test':'chisq'}
    pc_args_sci   = {'alpha':0.05 , 'indep_test':'sci'}

    globe_disc_args = {'alpha':3,'score_func': 'ACID'}
    globe_cont_args = {'alpha':3,'score_func': 'GLOBE'}
    
    boss_args = {'score_func':'local_score_CV_general'}
    
    
    #initialize the methods
    methods = [GRASPX(**ges_bdeu_args),GESX(**ges_bdeu_args), GESX(**ges_bic_args), TOPICX(**globe_disc_args), GLOBEX(**globe_disc_args),PCX(**pc_args_csq),PCX(**pc_args_kci),PCX(**pc_args_sci)]#,GRASPX(**ges_gen_args),GESX(**ges_gen_args)]
    
    cut_off = np.floor(len(methods) *0.5) #threshold of edge selection currently set to observing an edge in half of the algorithms
    
    print("Data: ",n ," x " ,d)
    print("To Run: ",[m.name_ for m in methods])
    print("Qualification cut-off: ",cut_off)
    
    cd         = CausalDiscover(methods,cut_off,methods[4])
    network    = cd.learn(dt,headers)
    confidence = cd.get_confidence(data,network)
    
    #statistical book keeping
    totals = np.eye(d)*0
    cache = {}
    
    #run the methods
    for m in methods:
        gc.collect()
        if m.name_ not in cache:
            cache[m.name_] = []
        print("Running: ",m.name_,".....",str(m.kwargs))    
        network = m.timed_run(dt,headers)
        cache[m.name_].append( (m.kwargs,network) )
        for i in range(d):
            for j in range(d):
                if network[i,j] == 1: 
                    totals[i,j]+=1
                

    pre_select = totals*0;
    
    print("Stats summary...")
    for i in range(d):
        for j in range(d):
            if totals[i,j]!=0: print(headers[i]," -> ", headers[j]," = ",totals[i,j])
            if (totals[i,j]+totals[j,i])>cut_off: pre_select[i,j]=1; pre_select[j,i]=1;
            

    print("Final Cut...")
    for i in range(d):
        for j in range(i+1,d):
            if pre_select[i,j]!=0 or pre_select[j,i]!=0: print(headers[i]," ---- ", headers[j], "(",totals[i,j]+totals[j,i],")")
            
            

    print("Running GLOBE...")
    globeX = GLOBEX(**globe_disc_args)
    network = globeX.run(dt,headers,pre_select)
    
    for j in range(d):
        p_set=[]
        p_idx=[]
        for i in range(d):
            if network[i,j]==1: p_set.append(headers[i]); p_idx.append(i)
        if len(p_set)>0:
            print(p_set," ----> ",headers[j],": ",globeX.get_confidence(dt,p_idx,j))
        else:
            print("[] ----> ",headers[j])
            
            
    print("Done...")
    
    #store stats
    store=True
    if store:
        with open('results_'+fname+".pkl", 'wb') as handle:
            pickle.dump(cache, handle, protocol=pickle.HIGHEST_PROTOCOL)
    
main()
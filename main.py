import pandas as pd
import numpy as np

# from methods.grasp import GRASPX
# from methods.ges import GESX
# from methods.pc import PCX
from methods.mixed_test_pc import MixedTestPC
# from methods.globe import GLOBEX
# from methods.topic import TOPICX

from CausalDiscovery import CausalDiscovery
from dataHandler import DataHandler

def main():
    # default parameters
    dirpath ="./data/"
    fname = "sachs.tsv"
    dh = DataHandler(dirpath+fname, delim='\t')
    data = dh.get_data()
    data_type = np.ones(data.shape, dtype=int) 
    headers = dh.get_headers()
    
    
    #define arguments for methods
    ges_bic_args  = {'score_func':"local_score_BIC"}
    ges_bdeu_args = {'score_func':"local_score_BDeu"}
    ges_gen_args  = {'score_func':"local_score_CV_general"}

    pc_args_kci   = {'alpha':0.05 , 'indep_test':'kci', 'kernelZ':'Polynomial'}
    pc_args_csq   = {'alpha':0.05 , 'indep_test':'chisq'}
    pc_args_sci   = {'alpha':0.05 , 'indep_test':'sci'}

    mixed_pc_args   = {'alpha':0.05 , 'cond_indep_test':'robust_parcorr', 'disc_cond_ind_test':'gsquared',
                       'mixed_cond_ind_test':'regressionCI'}

    globe_disc_args = {'alpha':3,'score_func': 'ACID','regularize':'full'}
    globe_cont_args = {'alpha':3,'score_func': 'GLOBE'}
    
    #initialize the methods
    # methods = [GLOBEX(**globe_disc_args),GRASPX(**ges_bdeu_args),GESX(**ges_bdeu_args), GESX(**ges_bic_args), TOPICX(**globe_disc_args), PCX(**pc_args_csq),PCX(**pc_args_sci)]
    methods = [MixedTestPC(**mixed_pc_args)]

    cols2disc  = [i for i in range(data.shape[1])]
    cd         = CausalDiscovery(methods)
    network    = cd.learn(data,data_type,headers,cols2disc)
    confidence = cd.get_confidence(network)
    
    for c in confidence: 

        pa_set = []
        child = headers[c[1]]
        for pa in c[0]:
            pa_set.append(headers[pa])

        conf = confidence[c]
        print(pa_set,"-->",child,": ",conf)
    
    
    store=False
    if store: cd.save_to_file(fname)
    
main()
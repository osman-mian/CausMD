import numpy as np
import pickle
import gc        #garbage collector
from utils import non_int_to_disc

class CausalDiscovery:
    
    def __init__(self,methods,cutoff=None,final_method=None):
        self.methods      = methods
        self.cutoff       = cutoff if cutoff is not None else np.floor(len(methods) *0.5)
        self.final_method = final_method if final_method is not None else methods[0]
        self.cache        = {}
        self.data         = None

    def learn(self,data,data_type,headers,cols2disc=[], prior=None):
        self.data = non_int_to_disc(data.copy(), cols2disc, 0 )  #take non integer discrete columns and replace those values with integer indexes
        self.data_type = data_type
        self.cache = {}
        n,d = data.shape
        totals = np.eye(d)*0
        
        for m in self.methods:
            gc.collect()
            if m.name_ not in self.cache:
                self.cache[m.name_] = []
            try:
                print("Running: ",m.name_,".....",str(m.kwargs))  
                network = m.timed_run(self.data,self.data_type,headers,prior)
                #print(network)
            except Exception as e:
                print("Failed to run", m.name_)
                print(e)
                continue
            
            self.cache[m.name_].append( (m.kwargs,network) )
            
            for i in range(d):
                for j in range(d):
                    if network[i,j] == 1: 
                        totals[i,j]+=1
                                                                  
        pre_select = totals*0;
        for i in range(d):
            for j in range(d):
                if (totals[i,j]+totals[j,i])>self.cutoff: pre_select[i,j]=1; pre_select[j,i]=1;
            

        graph  = self.final_method.timed_run(self.data,self.data_type,headers,pre_select)
        return graph
                                                                  
                                                                  
    def get_confidence(self,graph):
        n,d = self.data.shape
        conf = {}
        for j in range(d):
            p_set=[]
            p_idx=[]
            for i in range(d):
                if graph[i,j]==1: p_idx.append(i)

            if len(p_idx)>0:
                conf[(tuple(p_idx),j)] = self.final_method.get_confidence(self.data,p_idx,j)
            else:
                conf[(tuple(),j)] = 0

        return conf
                                                                       
    def save_to_file(self,fname):
        with open('./res/results_'+fname+".pkl", 'wb') as handle:
            pickle.dump(self.cache, handle, protocol=pickle.HIGHEST_PROTOCOL)

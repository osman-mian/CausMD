import pandas as pd
import numpy as np

class DataHandler:
    
    def __init__(self,fname,delim='\t'):
        self.X = pd.read_csv(fname, sep=delim,dtype=object)
        
        
    def get_data(self):
        return self.X.to_numpy()
    def get_headers(self):
        return self.X.columns.to_list()
        
    def remove_column(self,cname):
        del self.X[cname]
        self.headers.remove(cname)
        
    def discretize_column(self,cname):
        col= self.X[cname].tolist()
        distinct = list(set(col))
        distinct.sort()
        mapping = {distinct[value]:value for value in range(len(distinct))}
        print(mapping)
        transformed = np.array([mapping[j] for j in col],dtype=int)
        self.X[cname] = transformed
        
        
    def binarize_add_column(self,cname,delim=','):
        col= self.X[cname].tolist()
        X2 = self.X.copy()
        n,d = self.X.shape
        distinct = set()
        #find distinct values
        for val in col:
            result = set([x.strip() for x in val.split(delim)])
            distinct = distinct.union(result)

        print(self.X.shape)
        
        #now create one column each
        for dvalue in distinct:
            self.X[cname+'_'+dvalue] = pd.Series(dtype='int')
            self.X[cname+'_'+dvalue] = 0
        print(self.X.shape)
        #now assign the respective values to columns
        for i in range(n):
            split_vals = set([x.strip() for x in col[i].split(delim)])
            #import ipdb;ipdb.set_trace()
            for sv in split_vals:
                self.X.loc[i,cname+"_"+sv] = 1
                
        import ipdb;ipdb.set_trace()
        self.remove_column(cname)
        print(self.X)
        import ipdb;ipdb.set_trace()
        
        

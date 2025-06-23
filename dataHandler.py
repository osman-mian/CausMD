import pandas as pd
import numpy as np

class DataHandler:
    
    def __init__(self,fname,delim='\t'):
        self.X = pd.read_csv(fname, sep=delim,dtype=object)
        print("Loaded: ",fname)
        
        
    def get_data(self):
        return self.X.to_numpy()
    def get_headers(self):
        return self.X.columns.to_list()

    def remove_missing_rows(self):
        self.X = self.X.dropna(axis=0)
        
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
        
      
    #This will take a column that contains multiple comma seprated values in its field
    #For each distinct value we find, we will create a binary column and add to the frame. 0 means value is False, 1 means that value is true
    #This will increase the number of columns of the dataframe by the number of distinct values that exist in the chosen columns
    def binarize_add_column(self,cname,delim=','):
        col= self.X[cname].tolist()
        X2 = self.X.copy()
        n,d = self.X.shape
        distinct = set()
        
        #find distinct values
        for val in col:
            result = set([x.strip() for x in val.split(delim)])
            distinct = distinct.union(result)

        
        #Create one column each for unique values
        for dvalue in distinct:
            self.X[cname+'_'+dvalue] = pd.Series(dtype='int')
            self.X[cname+'_'+dvalue] = 0
        
        #assign the respective values to binarized columns
        for i in range(n):
            split_vals = set([x.strip() for x in col[i].split(delim)])
            for sv in split_vals:
                self.X.loc[i,cname+"_"+sv] = 1

                
        #Remove the column that was binarized
        self.remove_column(cname)
        
        

from methods.base import baseMethod
from causallearn.search.PermutationBased.GRaSP import grasp

class GRASPX(baseMethod):
    def __init__(self,**kw_args):
        super().__init__('GRASP',**kw_args)
        
    def run(self,data,data_type=None,headers=None,pre_select=None):
        n,d   = data.shape
        graph = None
        try:
            G      = grasp(data,**self.kwargs)
            graph  = G.graph
            for i in range(d):
                for j in range(d):
                    if graph[i,j]==-1 and graph[j,i]==1: 
                        graph[i,j]=1
                        graph[j,i]=0
                    elif graph[i,j]==-1 and graph[j,i]==-1: 
                        graph[i,j]=1
                        graph[j,i]=1
                    
        except Exception as e:
            print("Error running "+self.name_+": ")
            print(e)

        return graph
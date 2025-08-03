from methods.base import baseMethod
from methods.pcUtils.PC import pc

class PCX(baseMethod):
    def __init__(self,**kw_args):
        super().__init__('PC',**kw_args)
        
    def run(self,data,data_type=None,headers=None,pre_select=None):
        n,d   = data.shape
        graph = None
        try:
            Record = pc(data,show_progress=False,**self.kwargs)
            graph  = Record.G.graph

            #standardize the graph notation to be consistent with other methods, 
            #see causal-learn docs for edge interpretation of CPDAG returned by PC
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
    
